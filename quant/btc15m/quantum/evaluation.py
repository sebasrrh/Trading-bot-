"""Walk-forward evaluation, costs, metrics, and the quantum-vs-classical test.

Splits (chronological only; no random splits):
  * the last ``holdout_frac`` of rows is the final untouched test set; it is
    scored once, for the configurations chosen on the development part;
  * the development part is cut into ``folds`` expanding windows: fold k
    trains on everything before its test slice (minus an embargo), keeps
    the last ``val_frac`` of that training span (again behind an embargo)
    for early stopping, calibration and the trading threshold, then scores
    the test slice.

Trading rule for one row (simulated spot position for 15 minutes):
  E[R | x] = sum_k P(k | x) m_k, with m_k the mean 15-minute log return of
  class k in the training rows (binary models: the up / down halves);
  long if E[R] - C > thr, short if -E[R] - C > thr, else no trade.
  Net return of a trade: side * R - C, C = round-trip cost (fees + spread
  + slippage, in bps). thr is chosen on the validation slice from a grid.

Metrics per model: accuracy, macro F1, MCC, Brier (multi-class sum over
classes), log loss; trades, hit rate, mean net return per trade, EV per
trade, profit factor, Sharpe (sqrt(35040) * mean / sd of per-row net
returns, 0 when flat), maximum drawdown of the compounded equity; a
circular block bootstrap CI (block = 16 rows = 4 h) for the mean net
return per row; the same by volatility tercile (cut points from training).

Quantum vs classical (paired, same rows): block-bootstrap CI of the mean
per-row log-loss difference and of the mean per-row net-return
difference. Classification:
  A  quantum better: log-loss CI above 0 and better in most folds;
  B  computational: not worse (CI includes 0) and faster to train+predict;
  C  no advantage: classical better (CI below 0);
  D  inconclusive: CI includes 0.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .features import FEATURES, PCA, Standardizer

ROWS_PER_YEAR = 365 * 96


@dataclass
class EvalConfig:
    folds: int = 4
    holdout_frac: float = 0.2
    val_frac: float = 0.2
    embargo: int = 1
    cost_bps: float = 10.0
    thr_grid_bps: tuple = (0.0, 1.0, 2.0, 5.0, 10.0)
    block: int = 16
    n_boot: int = 1000
    seed: int = 0


# ---------------------------------------------------------------------------
# splits
# ---------------------------------------------------------------------------


def dev_holdout(n: int, cfg: EvalConfig):
    cut = int(n * (1 - cfg.holdout_frac))
    return np.arange(0, cut - cfg.embargo), np.arange(cut, n)


def walk_forward(n_dev: int, cfg: EvalConfig):
    """Yields (train, val, test) index arrays over the development rows."""
    start = n_dev // (cfg.folds + 1)
    edges = np.linspace(start, n_dev, cfg.folds + 1).astype(int)
    for k in range(cfg.folds):
        test = np.arange(edges[k], edges[k + 1])
        tr_end = edges[k] - cfg.embargo
        v0 = int(tr_end * (1 - cfg.val_frac))
        yield np.arange(0, v0 - cfg.embargo), np.arange(v0, tr_end), test


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def block_bootstrap_ci(x: np.ndarray, block: int, n_boot: int, seed: int, q=(2.5, 97.5)):
    """Circular block bootstrap CI of mean(x) (serially dependent rows)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    xx = np.concatenate([x, x[:block]])
    means = np.empty(n_boot)
    for b in range(n_boot):
        st = rng.integers(0, n, size=nb)
        means[b] = np.concatenate([xx[s:s + block] for s in st])[:n].mean()
    return tuple(float(v) for v in np.percentile(means, q))


def classification_metrics(p: np.ndarray, y: np.ndarray, classes: np.ndarray) -> dict:
    from sklearn.metrics import f1_score, matthews_corrcoef

    pred = classes[np.argmax(p, axis=1)]
    onehot = (y[:, None] == classes[None, :]).astype(float)
    pc = np.clip(p, 1e-9, 1.0)
    ll = -np.log(pc[np.arange(len(y)), np.searchsorted(classes, y)])
    return {"accuracy": float(np.mean(pred == y)), "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
            "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 else 0.0,
            "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))), "log_loss": float(ll.mean()), "_ll_rows": ll}


def expected_return(p: np.ndarray, m: np.ndarray) -> np.ndarray:
    return p @ m


def trade_returns(er: np.ndarray, R: np.ndarray, cost: float, thr: float) -> np.ndarray:
    side = np.where(er - cost > thr, 1.0, np.where(-er - cost > thr, -1.0, 0.0))
    return np.where(side != 0, side * R - cost, 0.0)


def trading_metrics(net: np.ndarray, cfg: EvalConfig) -> dict:
    tr = net[net != 0]
    eq = np.exp(np.cumsum(net))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    gp, gl = tr[tr > 0].sum(), -tr[tr < 0].sum()
    sd = net.std()
    win = tr[tr > 0]
    loss = tr[tr < 0]
    ci = block_bootstrap_ci(net, cfg.block, cfg.n_boot, cfg.seed)
    return {"trades": int(len(tr)), "trade_freq": float(len(tr) / max(len(net), 1)),
            "hit_rate": float(np.mean(tr > 0)) if len(tr) else np.nan,
            "mean_net_bps_per_trade": float(tr.mean() * 1e4) if len(tr) else 0.0,
            "ev_per_trade_bps": float((np.mean(tr > 0) * (win.mean() if len(win) else 0)
                                       - np.mean(tr < 0) * (-loss.mean() if len(loss) else 0)) * 1e4) if len(tr) else 0.0,
            "net_total_bps": float(net.sum() * 1e4), "profit_factor": float(gp / gl) if gl > 0 else np.nan,
            "sharpe": float(np.sqrt(ROWS_PER_YEAR) * net.mean() / sd) if sd > 0 else 0.0,
            "max_drawdown": float(np.max(1 - eq / peak)) if len(eq) else 0.0,
            "mean_net_bps_per_row_ci95": [ci[0] * 1e4, ci[1] * 1e4], "exposure": float(len(tr) / max(len(net), 1))}


# ---------------------------------------------------------------------------
# model wrappers: every model is a factory spec -> object with
#   fit(x, y, xv, yv) and predict_proba(x) (columns ordered as .classes)
# ---------------------------------------------------------------------------


@dataclass
class ModelSpec:
    name: str
    family: str  # 'quantum' | 'classical'
    target: str  # 'y' (three classes) | 'y_up' (binary)
    inputs: str  # 'pca' (the qubit budget) | 'full'
    make: Callable[[], object]
    describe: Optional[Callable[[object], dict]] = None


def logreg(C: float = 1.0, max_iter: int = 1000):
    """LogisticRegression with inverse regularization C, on any scikit-learn
    version (1.10 renamed it alpha = 1 / C and will drop C in 1.14)."""
    import inspect

    from sklearn.linear_model import LogisticRegression

    if "alpha" in inspect.signature(LogisticRegression).parameters:
        return LogisticRegression(alpha=1.0 / C, max_iter=max_iter)
    return LogisticRegression(C=C, max_iter=max_iter)


class _Sk:
    """scikit-learn style classifier adapter (validation slice unused)."""

    def __init__(self, est) -> None:
        self.est = est

    def fit(self, x, y, xv, yv):
        self.est.fit(x, y)
        self.classes = np.asarray(self.est.classes_)
        return self

    def predict_proba(self, x):
        return self.est.predict_proba(x)


def _val_logloss(p: np.ndarray, y: np.ndarray, classes: np.ndarray) -> float:
    pc = np.clip(p, 1e-9, 1.0)
    idx = np.searchsorted(classes, y)
    ok = (idx < len(classes)) & (classes[np.minimum(idx, len(classes) - 1)] == y)
    return float(-np.mean(np.log(np.where(ok, pc[np.arange(len(y)), np.minimum(idx, len(classes) - 1)], 1e-9))))


class _Tuned:
    """Equal tuning budget for every model: each candidate is fitted on the
    training rows and the one with the lowest validation log loss is kept
    (validation rows come after the training rows, behind an embargo)."""

    def __init__(self, makers: list) -> None:
        self.makers = makers
        self.chosen = None

    def fit(self, x, y, xv, yv):
        best = None
        for i, mk in enumerate(self.makers):
            m = mk().fit(x, y, xv, yv)
            ll = _val_logloss(m.predict_proba(xv), yv, np.asarray(m.classes))
            if best is None or ll < best[0]:
                best = (ll, i, m)
        self.val_logloss, self.chosen, self.model = best
        self.classes = np.asarray(self.model.classes)
        return self

    def predict_proba(self, x):
        return self.model.predict_proba(x)

    def describe(self) -> dict:
        d = self.model.describe() if hasattr(self.model, "describe") else {}
        return dict(d, candidate=self.chosen, candidates=len(self.makers), val_logloss=self.val_logloss)


class SVMCal:
    """Soft-margin SVM whose scores become probabilities by a multinomial
    logistic map fitted on the (later) validation rows: the same treatment
    for classical kernels and precomputed quantum kernels."""

    #: kernel SVMs keep the most recent rows only (O(N^2) Gram matrix); the same
    #: cap for classical and quantum kernels
    MAX_TRAIN = 3000

    def __init__(self, C: float = 1.0, kernel: str = "rbf", degree: int = 3, gram=None, seed: int = 0) -> None:
        self.C, self.kernel, self.degree, self.gram, self.seed = C, kernel, degree, gram, seed

    def _k(self, x):
        return self.gram.kernel(x, self.x_train) if self.gram is not None else x

    def fit(self, x, y, xv, yv):
        from sklearn.linear_model import LogisticRegression
        from sklearn.svm import SVC

        x, y = x[-self.MAX_TRAIN:], y[-self.MAX_TRAIN:]
        self.x_train = x
        if self.gram is not None:
            self.gram.prepare(x)
        kern = "precomputed" if self.gram is not None else self.kernel
        self.svc = SVC(kernel=kern, C=self.C, degree=self.degree, decision_function_shape="ovr",
                       random_state=self.seed).fit(self._k(x) if self.gram is not None else x, y)
        self.classes = np.asarray(self.svc.classes_)
        sv = self._scores(xv)
        self.cal = LogisticRegression(max_iter=1000).fit(sv, yv) if len(np.unique(yv)) > 1 else None
        return self

    def _scores(self, x):
        d = self.svc.decision_function(self._k(x) if self.gram is not None else x)
        return d[:, None] if d.ndim == 1 else d

    def predict_proba(self, x):
        if self.cal is None:
            return np.full((len(x), len(self.classes)), 1.0 / len(self.classes))
        p = self.cal.predict_proba(self._scores(x))
        out = np.zeros((len(x), len(self.classes)))
        for j, c in enumerate(self.cal.classes_):
            out[:, np.searchsorted(self.classes, c)] = p[:, j]
        return out

    def describe(self) -> dict:
        d = {"C": self.C, "kernel": self.kernel if self.gram is None else "quantum"}
        if self.gram is not None:
            d.update(self.gram.describe())
        return d


class _Q:
    """Quantum model adapter: VQC / QNN use the validation slice for early stopping."""

    def __init__(self, model, classes) -> None:
        self.model, self.classes = model, np.asarray(classes)

    def fit(self, x, y, xv, yv):
        if hasattr(self.model, "log"):
            self.model.fit(x, y, xv, yv)
        else:
            self.model.fit(x, y)
            self.classes = np.asarray(self.model.classes_)
        return self

    def predict_proba(self, x):
        return self.model.predict_proba(x)


class _Identity:
    def __call__(self, p):
        return p


class _Platt:
    """Picklable Platt map (the frozen paper models store it)."""

    def __init__(self, m) -> None:
        self.m = m

    def __call__(self, p):
        l2 = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        return self.m.predict_proba(l2[:, None])[:, 1]


def platt(p_val: np.ndarray, y_val: np.ndarray):
    """Platt scaling for a binary P(up): fitted on the validation slice."""
    from sklearn.linear_model import LogisticRegression

    lg = np.log(np.clip(p_val, 1e-6, 1 - 1e-6) / np.clip(1 - p_val, 1e-6, 1))
    if len(np.unique(y_val)) < 2:
        return _Identity()
    return _Platt(LogisticRegression().fit(lg[:, None], y_val))


# ---------------------------------------------------------------------------
# running a model over the walk-forward folds (and the holdout)
# ---------------------------------------------------------------------------


def _class_means(R: np.ndarray, y: np.ndarray, classes: np.ndarray, target: str) -> np.ndarray:
    if target == "y_up":
        return np.array([R[R <= 0].mean() if np.any(R <= 0) else 0.0, R[R > 0].mean() if np.any(R > 0) else 0.0])
    return np.array([R[y == k].mean() if np.any(y == k) else 0.0 for k in classes])


def score_split(pv: np.ndarray, pt: np.ndarray, classes: np.ndarray, target: str, df: pd.DataFrame,
                tr, va, te, cfg: EvalConfig) -> dict:
    """Trading rule and metrics for one split, from validation and test
    probabilities (shared by single models and ensembles)."""
    y = df[target].to_numpy(int)
    R = df["R"].to_numpy(float)
    mk = _class_means(R[tr], y[tr], classes, target)
    cost = cfg.cost_bps * 1e-4
    er_v, er_t = expected_return(pv, mk), expected_return(pt, mk)
    best_thr = max(cfg.thr_grid_bps, key=lambda t: trade_returns(er_v, R[va], cost, t * 1e-4).sum())
    net = trade_returns(er_t, R[te], cost, best_thr * 1e-4)
    cm = classification_metrics(pt, y[te], classes)
    return {"net": net, "ll": cm.pop("_ll_rows"), "cls": cm, "thr_bps": best_thr, "rows": te,
            "p_max": float(np.mean(np.max(pt, axis=1))), "er": er_t}


def run_split(spec: ModelSpec, df: pd.DataFrame, tr, va, te, cfg: EvalConfig, n_qubits: int) -> dict:
    X = df[list(FEATURES)].to_numpy(float)
    st = Standardizer().fit(X[tr])
    Xs = st.transform(X)
    if spec.inputs == "pca":
        pca = PCA(n_qubits).fit(Xs[tr])
        Xs = pca.transform(Xs)
    y = df[spec.target].to_numpy(int)
    m = spec.make()
    tracemalloc.start()
    t0 = time.perf_counter()
    m.fit(Xs[tr], y[tr], Xs[va], y[va])
    t_fit = time.perf_counter() - t0
    t1 = time.perf_counter()
    pv, pt = m.predict_proba(Xs[va]), m.predict_proba(Xs[te])
    t_pred = time.perf_counter() - t1
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    classes = np.asarray(m.classes)
    if spec.target == "y_up":  # Platt calibration on the validation slice
        cal = platt(pv[:, 1], y[va])
        pv = np.stack([1 - cal(pv[:, 1]), cal(pv[:, 1])], axis=1)
        pt = np.stack([1 - cal(pt[:, 1]), cal(pt[:, 1])], axis=1)
    out = score_split(pv, pt, classes, spec.target, df, tr, va, te, cfg)
    out.update(fit_s=t_fit, pred_s=t_pred, peak_mb=peak / 2 ** 20, describe=spec.describe(m) if spec.describe else {},
               raw={"pv": pv, "pt": pt, "classes": classes, "tr": tr, "va": va, "te": te})
    return out


def splits_for(n: int, cfg: EvalConfig, holdout: bool):
    dev, hold = dev_holdout(n, cfg)
    if holdout:
        n_va = int(len(dev) * cfg.val_frac)
        tr = np.arange(0, len(dev) - n_va - cfg.embargo)
        return [(tr, np.arange(len(dev) - n_va, len(dev)), hold)]
    return list(walk_forward(len(dev), cfg))


def summarize(name: str, family: str, target: str, inputs: str, res: List[dict], df: pd.DataFrame,
              cfg: EvalConfig, rv_cut: np.ndarray) -> dict:
    net = np.concatenate([r["net"] for r in res])
    ll = np.concatenate([r["ll"] for r in res])
    rows = np.concatenate([r["rows"] for r in res])
    regime = np.digitize(df["rv_60"].to_numpy()[rows], rv_cut)
    by_reg = {nm: trading_metrics(net[regime == i], cfg) | {"rows": int(np.sum(regime == i))}
              for i, nm in enumerate(("low_vol", "mid_vol", "high_vol"))}
    up_mkt = df["R"].to_numpy()[rows] > 0
    return {
        "family": family, "target": target, "inputs": inputs,
        "folds": [{"thr_bps": r["thr_bps"], "fit_s": r.get("fit_s", 0.0), "pred_s": r.get("pred_s", 0.0),
                   "peak_mb": r.get("peak_mb", 0.0), "log_loss": r["cls"]["log_loss"],
                   "net_total_bps": float(r["net"].sum() * 1e4)} for r in res],
        "classification": {k: float(np.mean([r["cls"][k] for r in res])) for k in res[0]["cls"]},
        "log_loss_pooled": float(ll.mean()), "trading": trading_metrics(net, cfg), "by_vol_regime": by_reg,
        "by_market_direction": {"up": trading_metrics(net[up_mkt], cfg), "down": trading_metrics(net[~up_mkt], cfg)},
        "fit_s": float(sum(r.get("fit_s", 0.0) for r in res)), "pred_s": float(sum(r.get("pred_s", 0.0) for r in res)),
        "peak_mb": float(max(r.get("peak_mb", 0.0) for r in res)), "confidence": float(np.mean([r["p_max"] for r in res])),
        "describe": res[-1].get("describe", {}), "_net": net, "_ll": ll, "_fold_ll": [r["cls"]["log_loss"] for r in res],
        "_rows": rows, "_er": np.concatenate([r["er"] for r in res]), "_splits": [r.get("raw") for r in res],
    }


def progress_line(name: str, r: dict) -> str:
    t = r["trading"]
    return (f"  {name:28s} logloss {r['log_loss_pooled']:.4f}  acc {r['classification']['accuracy']:.3f}"
            f"  trades {t['trades']:5d}  net/trade {t['mean_net_bps_per_trade']:+7.2f} bps  sharpe {t['sharpe']:+.2f}"
            f"  fit {r['fit_s']:.1f}s")


def evaluate(specs: List[ModelSpec], df: pd.DataFrame, cfg: EvalConfig, n_qubits: int,
             holdout: bool = False, progress: bool = True) -> Dict[str, dict]:
    """Walk-forward results per model (or the holdout when asked)."""
    splits = splits_for(len(df), cfg, holdout)
    out: Dict[str, dict] = {}
    rv_cut = np.nanpercentile(df["rv_60"].to_numpy()[splits[0][0]], [33.3, 66.7])
    for spec in specs:
        res = [run_split(spec, df, tr, va, te, cfg, n_qubits) for tr, va, te in splits]
        out[spec.name] = summarize(spec.name, spec.family, spec.target, spec.inputs, res, df, cfg, rv_cut)
        if progress:
            print(progress_line(spec.name, out[spec.name]), flush=True)
    return out


def compare(q: dict, c: dict, cfg: EvalConfig, n_tests: int = 1) -> dict:
    """Paired comparison on the same rows; positive = quantum better. The CI
    level is Bonferroni-adjusted for the number of comparisons made."""
    d_ll = c["_ll"] - q["_ll"]
    d_net = q["_net"] - c["_net"]
    a = 5.0 / max(n_tests, 1)
    qs = (a / 2, 100 - a / 2)
    ci_ll = block_bootstrap_ci(d_ll, cfg.block, max(cfg.n_boot, 2000), cfg.seed, qs)
    ci_net = block_bootstrap_ci(d_net, cfg.block, max(cfg.n_boot, 2000), cfg.seed + 1, qs)
    folds_better = int(sum(cq < cc for cq, cc in zip(q["_fold_ll"], c["_fold_ll"])))
    faster = (q["fit_s"] + q["pred_s"]) < (c["fit_s"] + c["pred_s"])
    if ci_ll[0] > 0 and folds_better > len(q["_fold_ll"]) / 2:
        cls = "A"
    elif ci_ll[1] < 0:
        cls = "C"
    elif faster:
        cls = "B"
    else:
        cls = "D"
    return {"ci_level_pct": 100 - a, "logloss_diff_mean": float(d_ll.mean()), "logloss_diff_ci95": list(ci_ll),
            "net_diff_bps_per_row": float(d_net.mean() * 1e4), "net_diff_ci95_bps": [ci_net[0] * 1e4, ci_net[1] * 1e4],
            "folds_quantum_better": folds_better, "quantum_faster": bool(faster), "class": cls}


def public(results: Dict[str, dict]) -> Dict[str, dict]:
    """Results without the per-row arrays (for JSON)."""
    return {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in results.items()}
