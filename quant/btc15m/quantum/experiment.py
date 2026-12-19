"""Reproducible quantum vs classical experiment for 15-minute BTC direction.

    python -m btc15m.quantum.experiment --days 120 --out artifacts_quantum      # real Coinbase candles
    python -m btc15m.quantum.experiment --synthetic signal --days 40           # positive control
    python -m btc15m.quantum.experiment --synthetic random --days 40           # negative control

Real data: Coinbase BTC-USD 1-minute candles (the venue the bot trades
against; BTC/USDT venues are not reachable from the US). The candles are
cached in the output folder, so a rerun uses identical data, and the report
records the data fingerprint, every configuration and the seeds.

Synthetic controls (the pipeline must find a planted signal and must not
find one in a random walk):
  signal: the next 15-minute drift is -kappa x the last 15-minute return
          plus a nonlinear term in the volume proxy, with GARCH-like volatility;
  random: a random walk with the same volatility process.

Pairs compared (same rows, same information where noted):
  vqc        vs mlp_pca, logistic_pca                   (binary, PCA inputs)
  qsvm_zz    vs rbf_svm_pca, poly_svm_pca               (three classes, PCA inputs)
  qsvm_angle (a classical kernel in disguise: control)
  qnn        vs xgboost_pca, lightgbm_pca               (three classes, PCA inputs)
  and the strongest classical models on all features (lightgbm_full, xgboost_full).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import platform
import time
from typing import Dict, List

import numpy as np

from .circuits import CircuitConfig, gradient_variance
from .ensemble import disagreement, ensemble
from .evaluation import (EvalConfig, ModelSpec, SVMCal, _Q, _Sk, _Tuned, compare, evaluate, logreg, progress_line, public,
                         splits_for)
from .features import build, fingerprint
from .quantum_kernel import KernelConfig, QuantumGram
from .vqc import QNNClassifier, TrainConfig, VQCClassifier

NS_MIN = 60_000_000_000


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def synthetic_minutes(days: float, kind: str = "signal", seed: int = 3, kappa: float = 0.35) -> Dict[int, tuple]:
    """1-minute OHLCV with (kind='signal') or without (kind='random') a planted
    15-minute predictable component."""
    rng = np.random.default_rng(seed)
    n = int(days * 1440)
    t0 = 1_767_225_600 * 1_000_000_000  # 2026-01-01 UTC
    lc, sig2 = np.log(60000.0), (8e-4) ** 2
    bars: Dict[int, tuple] = {}
    hist: List[float] = []
    vols: List[float] = []
    drift = 0.0
    for i in range(n):
        if i % 15 == 0 and len(hist) >= 16:
            past = hist[-1] - hist[-16]
            nv = float(np.tanh(np.sum(np.sign(np.diff(hist[-16:])) * np.array(vols[-15:])) / (np.sum(vols[-15:]) + 1e-9) * 3))
            drift = (-kappa * past + 4e-4 * (nv ** 2 - 0.3)) / 15 if kind == "signal" else 0.0
        e = rng.standard_normal()
        sig2 = 1e-8 + 0.05 * (sig2 ** 0.5 * e) ** 2 + 0.93 * sig2 + 0.02 * (8e-4) ** 2
        r = drift + np.sqrt(sig2) * e
        o = np.exp(lc)
        lc += r
        c = np.exp(lc)
        hi, lo = max(o, c) * (1 + abs(rng.normal(0, 2e-4))), min(o, c) * (1 - abs(rng.normal(0, 2e-4)))
        v = float(np.exp(rng.normal(0, 0.5)) * (1 + 3000 * abs(r)))
        bars[t0 + i * NS_MIN] = (o, hi, lo, c, v)
        hist.append(lc)
        vols.append(v)
    return bars


def load_bars(a) -> Dict[int, tuple]:
    if a.synthetic:
        return synthetic_minutes(a.days, a.synthetic, seed=a.seed + 3)
    cache = os.path.join(a.out, f"candles_{a.days:g}d.pkl")
    if os.path.exists(cache) and not a.refresh:
        with open(cache, "rb") as f:
            return pickle.load(f)
    from ..ta_strategy import fetch_candles

    end = int(time.time() // 60 * 60) * 1_000_000_000
    bars = fetch_candles(end - int(a.days * 86400) * 1_000_000_000, end)
    os.makedirs(a.out, exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(bars, f)
    return bars


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def specs(a) -> List[ModelSpec]:
    """Every model gets a small candidate grid, chosen on the validation rows
    by log loss (``_Tuned``): comparable tuning budgets for quantum and
    classical models (Bowles, Ahmed & Schuld, arXiv:2403.07059, show how
    uneven tuning manufactures 'quantum advantage')."""
    from sklearn.neural_network import MLPClassifier

    s = a.seed
    tc = TrainConfig(lr=a.lr, epochs=a.epochs, batch=a.batch, seed=s, shots=a.shots)
    nq = a.qubits
    circs = [CircuitConfig(n_qubits=nq, layers=a.layers, entangle=a.entangle, reupload=r) for r in (False, True)]
    out: List[ModelSpec] = []
    q = set(a.models.split(","))
    desc = lambda m: m.describe()  # noqa: E731

    def add(name, family, target, inputs, makers):
        if "all" in q or name in q or family in q or (family == "control" and "quantum" in q):
            out.append(ModelSpec(name, family, target, inputs, lambda mk=makers: _Tuned(mk), desc))

    def sk(est):
        return lambda: _Sk(est())

    # quantum
    add("vqc", "quantum", "y_up", "pca", [lambda c=c: _Q(VQCClassifier(c, tc), [0, 1]) for c in circs])
    add("qnn", "quantum", "y", "pca", [lambda c=c: _Q(QNNClassifier(c, tc), [0, 1, 2]) for c in circs])
    add("qsvm_zz", "quantum", "y", "pca",
        [lambda sc=sc: SVMCal(1.0, gram=QuantumGram(KernelConfig("zz", nq, 2, sc)), seed=s) for sc in (0.25, 0.5, 1.0)])
    # product-state kernel = prod cos^2(.): classically computable, a control, not a quantum model
    add("qsvm_angle", "control", "y", "pca",
        [lambda sc=sc: SVMCal(1.0, gram=QuantumGram(KernelConfig("angle", nq, 1, sc)), seed=s) for sc in (0.5, 1.0, 2.0)])
    # classical, same PCA inputs (equal information)
    add("logistic_pca", "classical", "y_up", "pca", [sk(lambda C=C: logreg(C, 1000)) for C in (0.01, 0.1, 1.0)])
    add("mlp_pca", "classical", "y_up", "pca",
        [sk(lambda al=al: MLPClassifier((16,), alpha=al, max_iter=400, random_state=s)) for al in (1e-3, 1e-1, 1.0)])
    add("rbf_svm_pca", "classical", "y", "pca", [lambda C=C: SVMCal(C, "rbf", seed=s) for C in (0.3, 1.0, 3.0)])
    add("poly_svm_pca", "classical", "y", "pca", [lambda C=C: SVMCal(C, "poly", 3, seed=s) for C in (0.3, 1.0, 3.0)])
    xg = [(50, 2), (150, 2), (150, 3), (400, 3)]
    lg = [(50, 4), (150, 4), (150, 8), (400, 8)]
    for inp in ("pca", "full"):
        add(f"xgboost_{inp}", "classical", "y", inp, [sk(lambda n=n, d=d: _xgb(s, n, d)) for n, d in xg])
        add(f"lightgbm_{inp}", "classical", "y", inp, [sk(lambda n=n, lv=lv: _lgb(s, n, lv)) for n, lv in lg])
    add("logistic_full", "classical", "y", "full", [sk(lambda C=C: logreg(C, 2000)) for C in (0.01, 0.1, 1.0)])
    return out


def _xgb(seed, n=200, depth=3):
    from xgboost import XGBClassifier

    return XGBClassifier(n_estimators=n, max_depth=depth, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=5, random_state=seed, n_jobs=2, verbosity=0)


def _lgb(seed, n=200, leaves=15):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(n_estimators=n, num_leaves=leaves, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, min_child_samples=50, random_state=seed, n_jobs=2, verbose=-1)


PAIRS = [("vqc", "mlp_pca"), ("vqc", "logistic_pca"), ("qsvm_zz", "rbf_svm_pca"), ("qsvm_zz", "poly_svm_pca"),
         ("qsvm_angle", "rbf_svm_pca"), ("qnn", "xgboost_pca"), ("qnn", "lightgbm_pca"), ("qnn", "lightgbm_full"),
         ("ensemble_all", "ensemble_classical")]

QUANTUM_MEMBERS = ["vqc", "qnn", "qsvm_zz"]
CLASSICAL_MEMBERS = ["xgboost_full", "lightgbm_full", "logistic_full", "mlp_pca", "rbf_svm_pca"]


def qaoa_selection(res: Dict[str, dict], seed: int = 0, max_n: int = 10) -> Dict:
    """Model D on the research models themselves: choose which single models
    to run together from their walk-forward net returns (QUBO fitted on the
    first half of the rows, scored on the second), QAOA vs classical solvers."""
    from .qaoa import select_strategies

    names = [k for k, v in res.items() if v["family"] in ("quantum", "classical")][:max_n]
    if len(names) < 3:
        return {}
    print(f"QAOA strategy selection over {len(names)} models:", flush=True)
    out = select_strategies({k: res[k]["_net"] for k in names}, budget=max(1, len(names) // 3), seed=seed)
    for m, v in out["methods"].items():
        print(f"  {m:20s} gap {v['gap']:.4f}  approx {v['approx_ratio']:.3f}  oos {v['oos_net_bps_total']:+8.1f} bps  "
              f"{v['seconds']:.2f} s  {','.join(v['selected'])}", flush=True)
    return out


def add_ensembles(res: Dict[str, dict], df, cfg: EvalConfig, holdout: bool, progress: bool = True) -> Dict:
    """Adds ensemble_all (quantum + classical) and ensemble_classical to
    ``res`` in place; returns the members' disagreement statistics."""
    splits = splits_for(len(df), cfg, holdout)
    rv_cut = np.nanpercentile(df["rv_60"].to_numpy()[splits[0][0]], [33.3, 66.7])
    cls = [m for m in CLASSICAL_MEMBERS if m in res]
    allm = [m for m in QUANTUM_MEMBERS if m in res] + cls
    if len(cls) >= 2:
        res["ensemble_classical"] = ensemble(res, cls, df, cfg, rv_cut, "ensemble_classical", "ensemble")
    if len(allm) > len(cls) and len(allm) >= 2:
        res["ensemble_all"] = ensemble(res, allm, df, cfg, rv_cut, "ensemble_all", "ensemble")
    if progress:
        for k in ("ensemble_classical", "ensemble_all"):
            if k in res:
                print(progress_line(k, res[k]), flush=True)
    return disagreement(res, allm) if len(allm) >= 2 else {}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def run(a) -> dict:
    np.random.seed(a.seed)
    t0 = time.perf_counter()
    bars = load_bars(a)
    df = build(bars, cost_bps=a.cost_bps, min_edge_bps=a.min_edge_bps)
    if a.max_rows and len(df) > a.max_rows:
        df = df.iloc[-a.max_rows:].reset_index(drop=True)
    cfg = EvalConfig(folds=a.folds, cost_bps=a.cost_bps, seed=a.seed)
    counts = df["y"].value_counts().to_dict()
    print(f"dataset: {len(df):,} rows of 15 min ({len(df) / 96:.1f} days) · DOWN {counts.get(0, 0)} UP {counts.get(1, 0)} "
          f"NEUTRAL {counts.get(2, 0)} · cost {a.cost_bps:g} bps · fingerprint {fingerprint(df)}", flush=True)
    sp = specs(a)
    print("walk-forward (development part):", flush=True)
    wf = evaluate(sp, df, cfg, a.qubits)
    dis = add_ensembles(wf, df, cfg, holdout=False)
    sel = qaoa_selection(wf, a.seed)
    todo = [(qn, cn) for qn, cn in PAIRS if qn in wf and cn in wf]
    pairs = {f"{qn} vs {cn}": compare(wf[qn], wf[cn], cfg, n_tests=len(todo)) for qn, cn in todo}
    hold = {}
    if a.holdout:
        print("final untouched holdout (scored once):", flush=True)
        hold = evaluate(sp, df, cfg, a.qubits, holdout=True)
        add_ensembles(hold, df, cfg, holdout=True)
    bp = {f"{n}q_{L}L": gradient_variance(CircuitConfig(n_qubits=n, layers=L, entangle=a.entangle), n_draws=48, seed=a.seed)
          for n in (2, 4, 6, 8) for L in (2, 6)}
    rep = {
        "experiment": "quantum vs classical, BTC 15-minute direction (research only, paper, no orders)",
        "data": {"source": f"synthetic:{a.synthetic}" if a.synthetic else "coinbase BTC-USD 1-minute candles",
                 "days": a.days, "rows": len(df), "fingerprint": fingerprint(df), "first_ts": int(df["ts"].iloc[0]),
                 "last_ts": int(df["ts"].iloc[-1]), "label_counts": {str(k): int(v) for k, v in counts.items()}},
        "config": {k: v for k, v in vars(a).items()}, "eval": vars(cfg) | {"thr_grid_bps": list(cfg.thr_grid_bps)},
        "env": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()},
        "walk_forward": public(wf), "pairs": pairs, "disagreement": dis, "qaoa_selection": sel, "holdout": public(hold) if hold else None,
        "barren_plateau_grad_var": bp, "runtime_s": time.perf_counter() - t0,
    }
    rep["fingerprint"] = hashlib.sha256(json.dumps(rep["config"], sort_keys=True, default=str).encode()
                                        + rep["data"]["fingerprint"].encode()).hexdigest()[:16]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "quantum_report.json"), "w") as f:
        json.dump(rep, f, indent=1, default=_json)
    with open(os.path.join(a.out, "quantum_report.md"), "w") as f:
        f.write(markdown(rep))
    print()
    print(markdown_pairs(rep))
    print(f"report: {a.out}/quantum_report.md  ({rep['runtime_s']:.0f} s)")
    return rep


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


CLASS_TEXT_CONTROL = "control: the product-state kernel is classically computable"
CLASS_TEXT = {"A": "quantum better (reproducible predictive gain)", "B": "computational gain only",
              "C": "no advantage: classical better", "D": "inconclusive"}


def markdown_pairs(rep: dict) -> str:
    lvl = next(iter(rep["pairs"].values()), {}).get("ci_level_pct", 95)
    lines = [f"CIs at {lvl:.2f} % (Bonferroni over {len(rep['pairs'])} comparisons); positive = quantum better.", "",
             "| comparison | log-loss gain (CI) | net gain bps/row (CI) | folds q. better | result |",
             "|---|---|---|---|---|"]
    for k, v in rep["pairs"].items():
        ci, cn = v["logloss_diff_ci95"], v["net_diff_ci95_bps"]
        lines.append(f"| {k} | {v['logloss_diff_mean']:+.4f} ({ci[0]:+.4f}, {ci[1]:+.4f}) | {v['net_diff_bps_per_row']:+.2f} "
                     f"({cn[0]:+.2f}, {cn[1]:+.2f}) | {v['folds_quantum_better']} | {v['class']}: {CLASS_TEXT[v['class']]}"
                     f"{' (' + CLASS_TEXT_CONTROL + ')' if k.startswith('qsvm_angle') else ''} |")
    lines.append("")
    lines.append("ensemble_all vs ensemble_classical: positive = adding the quantum members helps.")
    return "\n".join(lines)


def markdown(rep: dict) -> str:
    d = rep["data"]
    out = [f"# Quantum vs classical: BTC 15-minute direction (experimental)", "",
           f"Data: {d['source']}, {d['rows']:,} rows, fingerprint `{d['fingerprint']}`; report fingerprint `{rep['fingerprint']}`.",
           f"Cost per round trip: {rep['config']['cost_bps']} bps. Research only: simulated positions, no orders.", "",
           "## Walk-forward (development part)", "",
           "| model | family | log loss | accuracy | MCC | Brier | trades | net bps/trade | Sharpe | max DD | fit s | peak MB |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in rep["walk_forward"].items():
        c, t = v["classification"], v["trading"]
        out.append(f"| {k} | {v['family']} | {v['log_loss_pooled']:.4f} | {c['accuracy']:.3f} | {c['mcc']:+.3f} | {c['brier']:.4f} | "
                   f"{t['trades']} | {t['mean_net_bps_per_trade']:+.2f} | {t['sharpe']:+.2f} | {t['max_drawdown']:.3f} | "
                   f"{v['fit_s']:.1f} | {v['peak_mb']:.1f} |")
    out += ["", "## Quantum vs classical (paired, same rows)", "", markdown_pairs(rep), ""]
    if rep.get("holdout"):
        out += ["## Final holdout (scored once)", "", "| model | log loss | trades | net bps/trade | Sharpe |", "|---|---|---|---|---|"]
        for k, v in rep["holdout"].items():
            t = v["trading"]
            out.append(f"| {k} | {v['log_loss_pooled']:.4f} | {t['trades']} | {t['mean_net_bps_per_trade']:+.2f} | {t['sharpe']:+.2f} |")
        out.append("")
    dis = rep.get("disagreement") or {}
    if dis:
        out += ["## Ensemble", "", f"Members: {', '.join(dis['members'])}.",
                f"All members agree on the sign of E[R] on {dis['share_all_agree_on_sign'] * 100:.1f} % of rows; "
                f"mean pairwise correlation of E[R] {dis['mean_pairwise_corr_expected_return']:+.3f}.", ""]
        for k in ("ensemble_all", "ensemble_classical"):
            d = rep["walk_forward"].get(k, {}).get("describe", {})
            if d:
                out.append(f"- {k}: calibration {d.get('calibration')}, last-fold weights {d.get('weights')}")
        out.append("")
    sel = rep.get("qaoa_selection") or {}
    if sel:
        out += ["## QAOA strategy selection (Model D)", "",
                f"Choose {sel['budget']} of {len(sel['strategies'])} models from walk-forward net returns; "
                "QUBO fitted on the first half of the rows, scored out of sample on the second.", "",
                "| method | energy gap | approx. ratio | seconds | selected | OOS net bps | OOS Sharpe |", "|---|---|---|---|---|---|---|"]
        for m, v in sel["methods"].items():
            out.append(f"| {m} | {v['gap']:.4f} | {v['approx_ratio']:.3f} | {v['seconds']:.2f} | {', '.join(v['selected'])} | "
                       f"{v['oos_net_bps_total']:+.1f} | {v['oos_sharpe']:+.2f} |")
        out.append("")
    out += ["## Barren-plateau check", "", "Variance of d<Z0>/d theta0 over random parameters (shrinks exponentially on a plateau):", ""]
    out += [f"- {k}: {v:.2e}" for k, v in rep["barren_plateau_grad_var"].items()]
    return "\n".join(out) + "\n"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=float, default=120)
    ap.add_argument("--out", default="artifacts_quantum")
    ap.add_argument("--synthetic", choices=("signal", "random"), default=None)
    ap.add_argument("--refresh", action="store_true", help="download the candles again")
    ap.add_argument("--models", default="all", help="comma list of model names, 'quantum', 'classical' or 'all'")
    ap.add_argument("--qubits", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--entangle", default="ring", choices=("ring", "linear", "full", "none"))
    ap.add_argument("--reupload", action="store_true")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--shots", type=int, default=0, help="0 = exact; >0 = finite-shot inference")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--cost-bps", type=float, default=10.0, help="round-trip cost: fees + spread + slippage")
    ap.add_argument("--min-edge-bps", type=float, default=0.0)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--no-holdout", dest="holdout", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
