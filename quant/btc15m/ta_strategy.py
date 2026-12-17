"""Technical-indicator classifier strategy (Gaona, Rangel-Madariaga & Uribe,
"Intraday trading strategy selection under transaction costs with machine
learning", Front. Appl. Math. Stat. 12:1888767, 2026), adapted to Kalshi's
15-minute BTC contract.

What is taken from the paper
  * 1-minute OHLCV bars and its indicator set (Table 1): SMA(10), EMA(10),
    VWAP, MACD(12, 26) + signal(9), Stochastic %K(14) / %D(3), MOM(1), ROC(1),
    Bollinger Bands(20, 2), RSI(14).
  * Decision Tree, Random Forest and XGBoost classifiers with class weights.
  * Targets in both directions ("up" and "down"), several horizons, several
    training-window sizes.
  * Three stages, all walk-forward (no observation used to report results
    influenced any choice):
      1. preliminary selection of (training size, model, direction, horizon)
         with default hyperparameters, by the F-beta score with beta = 0.1
         (precision first);
      2. Bayesian hyperparameter search (Optuna TPE + Hyperband pruning) over
         rolling validation windows, same objective;
      3. final rolling-window out-of-sample evaluation.
  * Trade only when the classifier says 1 for its direction.

What had to change for a binary contract (not in the paper)
  * The paper's target is "the price moves more than the round-trip cost
    within h minutes". A Kalshi contract pays $1 if BTC's 60 s average at the
    close is at or above the window's strike K, so the target is that outcome:
    up = YES wins, down = NO wins. The horizon h is minutes left to the close,
    and the bet is placed at that minute only.
  * The indicators are made scale-free (relative to the close) so a model
    trained at one price level works at another, and two contract inputs are
    added, without which the outcome cannot be predicted: the distance from the
    price to K, in bps and in units of recent 1-minute volatility.
  * Cost enters at the bet, not in the label: the classifier's probability is
    calibrated (Platt, on the out-of-sample stage-3 predictions) and the bet
    still has to clear the same edge-after-fees rule as the other strategies
    against Kalshi's live price.

Commands (run on a machine that can reach Coinbase and Kalshi):

    python -m btc15m.ta_strategy train --days 60 --out artifacts_ta
    python -m btc15m.ta_strategy train --synthetic --days 6 --out /tmp/ta   # offline smoke test

The live engine then runs it as a third paper strategy ("TA") next to the
model and the formula when ``artifacts_ta/ta_model.pkl`` exists.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import pickle
import time
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .core import NS_PER_S, window_end_ns, window_id

NS_MIN = 60 * NS_PER_S
HORIZONS = (1, 3, 5, 10, 14)  # minutes left to the close (15 would need K before it is published)
MODELS = ("dt", "rf", "xgb")
MODEL_NAMES = {"dt": "Decision Tree", "rf": "Random Forest", "xgb": "XGBoost"}
BETA = 0.10

FEATURES = (
    "sma10_rel", "ema10_rel", "vwap_rel", "macd_rel", "macd_signal_rel", "macd_hist_rel",
    "stoch_k", "stoch_d", "mom1_rel", "roc1", "bb_mid_rel", "bb_up_rel", "bb_low_rel", "bb_pctb", "rsi14",
    "vol_ratio20",
    # contract inputs (not in the paper; see the module docstring)
    "dist_bps", "dist_z",
)


# --------------------------------------------------------------------------
# Bars and indicators (shared by training and live: same code, same inputs)
# --------------------------------------------------------------------------


def bars_frame(bars: Dict[int, Tuple[float, float, float, float, float]], start_ns: int, end_ns: int) -> pd.DataFrame:
    """Minute bars [start, end) as a DataFrame indexed by minute start (ns).
    Minutes with no trades (absent from Coinbase candles) carry the previous
    close with zero volume."""
    idx = np.arange(start_ns - start_ns % NS_MIN, end_ns, NS_MIN, dtype=np.int64)
    rows = [bars.get(int(t)) for t in idx]
    o = np.array([r[0] if r else np.nan for r in rows])
    h = np.array([r[1] if r else np.nan for r in rows])
    lo = np.array([r[2] if r else np.nan for r in rows])
    c = np.array([r[3] if r else np.nan for r in rows])
    v = np.array([r[4] if r else 0.0 for r in rows])
    c = pd.Series(c).ffill().to_numpy()
    for a in (o, h, lo):
        m = np.isnan(a)
        a[m] = c[m]
    return pd.DataFrame({"o": o, "h": h, "l": lo, "c": c, "v": v}, index=idx)


def indicator_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The paper's Table 1 indicators, made scale-free (relative to the close)."""
    c, h, lo, v = df["c"], df["h"], df["l"], df["v"]
    out = pd.DataFrame(index=df.index)
    sma10 = c.rolling(10).mean()
    ema10 = c.ewm(span=10, adjust=False, min_periods=10).mean()
    ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
    tp = (h + lo + c) / 3.0
    day = pd.Series(df.index // (86400 * NS_PER_S), index=df.index)
    pv = (tp * v).groupby(day).cumsum()
    vv = v.groupby(day).cumsum()
    vwap = (pv / vv.where(vv > 0)).fillna(tp)
    ll14, hh14 = lo.rolling(14).min(), h.rolling(14).max()
    rng = (hh14 - ll14).where(lambda x: x > 0)
    k = 100.0 * (c - ll14) / rng
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    up, low = mid + 2 * sd, mid - 2 * sd
    dc = c.diff()
    gain = dc.clip(lower=0).rolling(14).mean()
    loss = (-dc).clip(lower=0).rolling(14).mean()
    rs = gain / loss.where(loss > 0)
    rsi = (100.0 - 100.0 / (1.0 + rs)).where(loss > 0, 100.0).where(gain.notna())
    out["sma10_rel"] = np.log(sma10 / c)
    out["ema10_rel"] = np.log(ema10 / c)
    out["vwap_rel"] = np.log(vwap / c)
    out["macd_rel"] = macd / c
    out["macd_signal_rel"] = sig / c
    out["macd_hist_rel"] = (macd - sig) / c
    out["stoch_k"] = k
    out["stoch_d"] = k.rolling(3).mean()
    out["mom1_rel"] = dc / c
    out["roc1"] = c / c.shift(1) - 1.0
    out["bb_mid_rel"] = np.log(mid / c)
    out["bb_up_rel"] = np.log(up / c)
    out["bb_low_rel"] = np.log(low / c)
    out["bb_pctb"] = (c - low) / (up - low).where(lambda x: x > 0)
    out["rsi14"] = rsi
    out["vol_ratio20"] = v / v.rolling(20).mean().where(lambda x: x > 0)
    out["sd1m_60"] = np.log(c).diff().rolling(60, min_periods=20).std(ddof=0)
    out["close"] = c
    return out


def row_features(ind: pd.DataFrame, t_dec_ns: int, strike: float, h_min: int) -> Optional[np.ndarray]:
    """Feature vector for a bet placed at ``t_dec`` (a minute boundary), using
    only bars that closed by then (the last is the minute [t_dec-60s, t_dec))."""
    key = t_dec_ns - NS_MIN
    if key not in ind.index or not (strike > 0):
        return None
    r = ind.loc[key]
    c = float(r["close"])
    if not (c > 0):
        return None
    dist = math.log(c / strike)
    sd = float(r["sd1m_60"])
    vals = [float(r[f]) for f in FEATURES[:-2]]
    vals.append(dist * 1e4)
    vals.append(dist / (sd * math.sqrt(h_min)) if sd > 0 else math.nan)
    return np.array(vals, dtype=float)


# --------------------------------------------------------------------------
# Historical data: Coinbase 1-minute candles, Kalshi settled markets
# --------------------------------------------------------------------------

COINBASE_CANDLES = "https://api.exchange.coinbase.com/products/{product}/candles"


def _http_json(url: str, timeout: float = 15.0):
    from .live_feed import ssl_context

    req = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.1"})
    with urllib.request.urlopen(req, timeout=timeout, context=ssl_context() if url.startswith("https://") else None) as r:
        return json.loads(r.read().decode())


def _iso(ns: int) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ns // NS_PER_S))


def parse_candles(rows) -> Dict[int, Tuple[float, float, float, float, float]]:
    """Coinbase rows [time, low, high, open, close, volume] -> {minute_ns: (o,h,l,c,v)}."""
    out = {}
    for r in rows or []:
        t, low, high, op, cl, vol = r[:6]
        out[int(t) * NS_PER_S] = (float(op), float(high), float(low), float(cl), float(vol))
    return out


def fetch_candles(start_ns: int, end_ns: int, product: str = "BTC-USD", get=_http_json, progress: bool = True,
                  pause_s: float = 0.15) -> Dict[int, tuple]:
    """1-minute candles for [start, end), 300 per request (Coinbase's limit)."""
    bars: Dict[int, tuple] = {}
    t = start_ns - start_ns % NS_MIN
    n = 0
    while t < end_ns:
        e = min(t + 300 * NS_MIN, end_ns)
        url = COINBASE_CANDLES.format(product=product) + f"?granularity=60&start={_iso(t)}&end={_iso(e - NS_MIN)}"
        for attempt in range(5):
            try:
                bars.update(parse_candles(get(url)))
                break
            except Exception as ex:  # noqa: BLE001 - rate limit / network: back off
                if attempt == 4:
                    raise
                time.sleep(1.0 + 2 * attempt)
                if progress:
                    print(f"  retry candles ({type(ex).__name__})", flush=True)
        t = e
        n += 1
        if progress and n % 40 == 0:
            print(f"  candles: {len(bars):,} minutes, up to {_iso(t)}", flush=True)
        time.sleep(pause_s)
    return {k: v for k, v in bars.items() if start_ns <= k < end_ns}


def fetch_kalshi_settled(start_ns: int, end_ns: int, bases: Sequence[str] = (), series: str = "KXBTC15M",
                         get=_http_json, progress: bool = True) -> Dict[int, Tuple[float, int]]:
    """{window_id: (floor_strike, y)} from Kalshi's settled 15-minute markets."""
    from .kalshi import DEFAULT_BASES, parse_market

    out: Dict[int, Tuple[float, int]] = {}
    for base in tuple(bases) or DEFAULT_BASES:
        cursor, pages = "", 0
        try:
            while True:
                url = (f"{base}/markets?series_ticker={series}&status=settled&limit=1000"
                       f"&min_close_ts={start_ns // NS_PER_S}&max_close_ts={end_ns // NS_PER_S}" + (f"&cursor={cursor}" if cursor else ""))
                j = get(url)
                for m in j.get("markets") or []:
                    try:
                        km = parse_market(m)
                    except (KeyError, ValueError):
                        continue
                    if km.is_15m_window and km.result in ("yes", "no") and km.floor_strike == km.floor_strike:
                        out[km.window_id] = (km.floor_strike, 1 if km.result == "yes" else 0)
                cursor = j.get("cursor") or ""
                pages += 1
                if not cursor or pages > 200:
                    break
            if progress:
                print(f"  Kalshi settled markets from {base}: {len(out):,}", flush=True)
            return out
        except Exception as ex:  # noqa: BLE001 - try the other host
            if progress:
                print(f"  Kalshi history from {base} failed: {type(ex).__name__}: {ex}", flush=True)
    return out


def proxy_window(ind: pd.DataFrame, bars_df: pd.DataFrame, wid: int) -> Optional[Tuple[float, int]]:
    """(K, y) from 1-minute bars when Kalshi's own is not available: the mean
    of the minute before the open / before the close (60 s averages)."""
    t_close = window_end_ns(wid)
    t_open = t_close - 15 * NS_MIN
    a, b = t_open - NS_MIN, t_close - NS_MIN
    if a not in bars_df.index or b not in bars_df.index:
        return None
    ra, rb = bars_df.loc[a], bars_df.loc[b]
    k = float(ra[["o", "h", "l", "c"]].mean())
    s_t = float(rb[["o", "h", "l", "c"]].mean())
    return k, int(s_t >= k)


@dataclass
class Dataset:
    X: Dict[int, np.ndarray]  # h -> features (n_windows, n_features), time ordered
    y: Dict[int, np.ndarray]  # h -> 1 if YES won
    wid: Dict[int, np.ndarray]
    official: int = 0
    proxy: int = 0


def build_dataset(bars: Dict[int, tuple], labels: Dict[int, Tuple[float, int]], horizons=HORIZONS,
                  use_proxy: bool = True) -> Dataset:
    if not bars:
        raise ValueError("no bars")
    t0, t1 = min(bars), max(bars) + NS_MIN
    bdf = bars_frame(bars, t0, t1)
    ind = indicator_frame(bdf)
    w_first = window_id(t0 + 120 * NS_MIN)  # indicators need ~2 h of history (VWAP from the day start)
    w_last = window_id(t1 - 1)
    X = {h: [] for h in horizons}
    Y = {h: [] for h in horizons}
    W = {h: [] for h in horizons}
    n_off = n_px = 0
    for w in range(w_first, w_last):
        lab = labels.get(w)
        if lab is not None:
            n_off += 1
        elif use_proxy:
            lab = proxy_window(ind, bdf, w)
            if lab is None:
                continue
            n_px += 1
        else:
            continue
        k, y = lab
        for h in horizons:
            f = row_features(ind, window_end_ns(w) - h * NS_MIN, k, h)
            if f is None or not np.isfinite(f).all():
                continue
            X[h].append(f)
            Y[h].append(y)
            W[h].append(w)
    return Dataset({h: np.array(X[h]) for h in horizons}, {h: np.array(Y[h], dtype=int) for h in horizons},
                   {h: np.array(W[h], dtype=np.int64) for h in horizons}, n_off, n_px)


# --------------------------------------------------------------------------
# Models, F-beta, walk-forward stages
# --------------------------------------------------------------------------


def make_model(name: str, params: Optional[dict] = None, seed: int = 77):
    p = dict(params or {})
    w_pos = p.pop("w_pos", None)
    if name == "dt":
        from sklearn.tree import DecisionTreeClassifier

        cw = {0: 1.0, 1: w_pos} if w_pos else "balanced"
        return DecisionTreeClassifier(random_state=seed, class_weight=cw, **p)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier

        cw = {0: 1.0, 1: w_pos} if w_pos else "balanced"
        return RandomForestClassifier(random_state=seed, class_weight=cw, n_jobs=-1, **{"n_estimators": 200, **p})
    if name == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(random_state=seed, n_jobs=0, verbosity=0, eval_metric="logloss",
                             **({"scale_pos_weight": w_pos} if w_pos else {}), **{"n_estimators": 200, **p})
    raise ValueError(name)


def _fit(name, params, X, y, seed=77):
    m = make_model(name, params, seed)
    if name in ("dt", "rf") or (params or {}).get("w_pos"):
        m.fit(X, y)
    else:  # xgb default: balance like class_weight='balanced'
        pos = max(int(y.sum()), 1)
        m.set_params(scale_pos_weight=(len(y) - pos) / pos)
        m.fit(X, y)
    return m


def scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    from sklearn.metrics import f1_score, fbeta_score, precision_score, recall_score

    return {"precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "fbeta": float(fbeta_score(y_true, y_pred, beta=BETA, zero_division=0)),
            "signals": int(y_pred.sum()), "n": int(len(y_pred)), "base_rate": float(y_true.mean()) if len(y_true) else math.nan}


def target(y_yes: np.ndarray, direction: str) -> np.ndarray:
    return y_yes if direction == "up" else 1 - y_yes


@dataclass
class TrainConfig:
    sizes: Tuple[int, ...] = (500, 1000, 2000)  # training windows (observations per horizon)
    n_sel: int = 250  # stage-1 selection window
    n_val: int = 250  # stage-2 rolling validation window
    n_test: int = 250  # stage-3 rolling test window
    max_val_iters: int = 4  # stage-2 rolling iterations per trial
    trials: int = 40
    startup_trials: int = 10
    split: float = 0.6  # stages 1-2 use the first 60 % of time; stage 3 the rest
    seed: int = 77
    models: Tuple[str, ...] = MODELS
    horizons: Tuple[int, ...] = HORIZONS
    directions: Tuple[str, ...] = ("up", "down")


def _dist_only(Xtr, ytr, Xte):
    """Benchmark classifier: logistic regression on the vol-scaled distance to K."""
    from sklearn.linear_model import LogisticRegression

    c = [FEATURES.index("dist_z")]
    lr = LogisticRegression(class_weight="balanced").fit(Xtr[:, c], ytr)
    return lr.predict(Xte[:, c]), lr.predict_proba(Xte[:, c])[:, 1]


def stage1(ds: Dataset, cfg: TrainConfig, n_dev: Dict[int, int], progress=True) -> List[dict]:
    """Ranked by F-beta *skill*: the configuration's F-beta minus that of the
    distance-only benchmark on the same rows. Near the close the outcome is
    almost decided, so raw precision rises for any model as h shrinks (and
    Kalshi's price already reflects it); the skill keeps the paper's metric
    while comparing horizons fairly."""
    rows = []
    for d in cfg.directions:
        for h in cfg.horizons:
            X, Y = ds.X[h], target(ds.y[h], d)
            for s in cfg.sizes:
                if s + cfg.n_sel > n_dev[h]:
                    continue
                te = slice(s, s + cfg.n_sel)
                fb0 = scores(Y[te], _dist_only(X[:s], Y[:s], X[te])[0])["fbeta"]
                for m in cfg.models:
                    mod = _fit(m, None, X[:s], Y[:s], cfg.seed)
                    sc = scores(Y[te], mod.predict(X[te]))
                    rows.append({"size": s, "model": m, "direction": d, "h": h, **sc, "fbeta_dist_only": fb0,
                                 "fbeta_skill": sc["fbeta"] - fb0})
    rows.sort(key=lambda r: (-r["fbeta_skill"], -r["fbeta"]))
    if progress:
        print("stage 1 (default hyperparameters), best 10 by F-beta skill over the distance-only benchmark (beta = 0.1):")
        print(f"  {'size':>5} {'model':<14} {'target':<10} {'prec':>6} {'recall':>6} {'F1':>6} {'Fb':>6} {'Fb dist':>7} {'skill':>6} {'signals':>8}")
        for r in rows[:10]:
            print(f"  {r['size']:>5} {MODEL_NAMES[r['model']]:<14} {('T' + str(r['h']) + '_' + r['direction']):<10} "
                  f"{r['precision']:6.3f} {r['recall']:6.3f} {r['f1']:6.3f} {r['fbeta']:6.3f} {r['fbeta_dist_only']:7.3f} "
                  f"{r['fbeta_skill']:+6.3f} {r['signals']:>4}/{r['n']}")
    return rows


def _suggest(trial, m: str) -> dict:
    p = {"max_depth": trial.suggest_int("max_depth", 3, 15), "w_pos": trial.suggest_float("w_pos", 0.5, 3.0)}
    if m == "dt":
        p.update(min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
                 min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                 splitter=trial.suggest_categorical("splitter", ["best", "random"]),
                 criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]))
    elif m == "rf":
        p.update(n_estimators=trial.suggest_int("n_estimators", 50, 500),
                 min_samples_split=trial.suggest_int("min_samples_split", 2, 10),
                 min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 10),
                 max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
                 criterion=trial.suggest_categorical("criterion", ["gini", "entropy"]))
    else:
        p.update(n_estimators=trial.suggest_int("n_estimators", 10, 400),
                 learning_rate=trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
                 subsample=trial.suggest_float("subsample", 0.4, 1.0),
                 colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
                 reg_alpha=trial.suggest_float("reg_alpha", 1e-6, 10.0, log=True),
                 reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 5.0, log=True),
                 min_child_weight=trial.suggest_float("min_child_weight", 1.0, 20.0),
                 gamma=trial.suggest_float("gamma", 0.0, 5.0))
    return p


def stage2(ds: Dataset, cfg: TrainConfig, best: dict, n_dev: int, progress=True) -> Tuple[dict, float]:
    """Optuna TPE + Hyperband over rolling validation windows (cumulative F-beta)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    h, d, s, m = best["h"], best["direction"], best["size"], best["model"]
    X, Y = ds.X[h], target(ds.y[h], d)
    starts = list(range(0, max(n_dev - s - cfg.n_val, -1) + 1, cfg.n_val))[: cfg.max_val_iters]
    if not starts:
        return {}, best["fbeta"]

    def objective(trial):
        p = _suggest(trial, m)
        yt, yp = [], []
        for r, i in enumerate(starts):
            mod = _fit(m, p, X[i:i + s], Y[i:i + s], cfg.seed)
            sl = slice(i + s, i + s + cfg.n_val)
            yt.append(Y[sl])
            yp.append(mod.predict(X[sl]))
            fb = scores(np.concatenate(yt), np.concatenate(yp))["fbeta"]
            trial.report(fb, r)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return fb

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=cfg.seed, n_startup_trials=cfg.startup_trials, n_ei_candidates=32),
                                pruner=optuna.pruners.HyperbandPruner(min_resource=1, max_resource=len(starts), reduction_factor=2))
    study.optimize(objective, n_trials=cfg.trials, show_progress_bar=False)
    bp = dict(study.best_params)
    if progress:
        print(f"stage 2 (Optuna TPE + Hyperband, {cfg.trials} trials, {len(starts)} rolling windows): "
              f"best F-beta {study.best_value:.3f} with {bp}")
    return bp, float(study.best_value)


def _platt(score: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    z = np.log(np.clip(score, 1e-4, 1 - 1e-4) / (1 - np.clip(score, 1e-4, 1 - 1e-4))).reshape(-1, 1)
    lr = LogisticRegression().fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def platt_apply(a: float, b: float, score: float) -> float:
    s = min(max(score, 1e-4), 1 - 1e-4)
    return 1.0 / (1.0 + math.exp(-(a * math.log(s / (1 - s)) + b)))


def stage3(ds: Dataset, cfg: TrainConfig, sel: dict, params: dict, n_dev: int, progress=True) -> dict:
    """Rolling out-of-sample evaluation on the last (1 - split) of the data."""
    from sklearn.linear_model import LogisticRegression

    h, d, s, m = sel["h"], sel["direction"], sel["size"], sel["model"]
    X, Yy = ds.X[h], ds.y[h]
    Y = target(Yy, d)
    i = n_dev
    yt, yp, sc, yy, base, bpred = [], [], [], [], [], []
    while i + 1 <= len(Y) and i - s >= 0:
        e = min(i + cfg.n_test, len(Y))
        mod = _fit(m, params, X[i - s:i], Y[i - s:i], cfg.seed)
        yt.append(Y[i:e])
        yp.append(mod.predict(X[i:e]))
        sc.append(mod.predict_proba(X[i:e])[:, 1])
        yy.append(Yy[i:e])
        # benchmark: logistic regression on the distance to the strike only
        cols = [FEATURES.index("dist_z")]
        lr = LogisticRegression().fit(X[i - s:i][:, cols], Yy[i - s:i])
        base.append(lr.predict_proba(X[i:e][:, cols])[:, 1])
        bpred.append(_dist_only(X[i - s:i], Y[i - s:i], X[i:e])[0])
        i = e
    if not yt:
        return {}
    yt, yp, sc, yy, base, bpred = map(np.concatenate, (yt, yp, sc, yy, base, bpred))
    res = scores(yt, yp)
    res["fbeta_dist_only"] = scores(yt, bpred)["fbeta"]
    res["precision_dist_only"] = scores(yt, bpred)["precision"]
    a, b = _platt(sc, yt)
    p_dir = np.array([platt_apply(a, b, x) for x in sc])
    p_yes = p_dir if d == "up" else 1 - p_dir
    res.update(platt=(a, b), n_oos=int(len(yt)), brier_ta=float(np.mean((p_yes - yy) ** 2)),
               brier_dist_only=float(np.mean((base - yy) ** 2)), brier_coin=float(np.mean((0.5 - yy) ** 2)))
    sig = yp == 1
    res["hit_rate_on_signals"] = float(yt[sig].mean()) if sig.any() else math.nan
    if progress:
        print(f"stage 3 (out of sample, {res['n_oos']} windows): precision {res['precision']:.3f}, recall {res['recall']:.3f}, "
              f"F1 {res['f1']:.3f}, F-beta {res['fbeta']:.3f}, signals {res['signals']}")
        print(f"  distance-only benchmark: precision {res['precision_dist_only']:.3f}, F-beta {res['fbeta_dist_only']:.3f} "
              f"-> skill {res['fbeta'] - res['fbeta_dist_only']:+.3f}")
        print(f"  Brier of the calibrated probability {res['brier_ta']:.4f} vs distance-to-strike only "
              f"{res['brier_dist_only']:.4f} vs coin flip {res['brier_coin']:.4f} (lower is better)")
    return res


@dataclass
class TAArtifact:
    model: object
    model_name: str
    params: dict
    direction: str
    h: int
    size: int
    platt: Tuple[float, float]
    features: Tuple[str, ...] = FEATURES
    report: dict = field(default_factory=dict)

    def describe(self) -> str:
        return f"{MODEL_NAMES[self.model_name]}, {self.direction}, {self.h} min before the close, trained on {self.size} windows"

    def p_dir(self, x: np.ndarray) -> Tuple[float, int]:
        """(calibrated probability the selected direction wins, classifier signal 0/1)."""
        x = x.reshape(1, -1)
        score = float(self.model.predict_proba(x)[0, 1])
        return platt_apply(*self.platt, score), int(self.model.predict(x)[0])


def train(ds: Dataset, cfg: TrainConfig = TrainConfig(), progress: bool = True) -> TAArtifact:
    n_dev = {h: int(len(ds.y[h]) * cfg.split) for h in cfg.horizons}
    if progress:
        print(f"dataset: {min(len(ds.y[h]) for h in cfg.horizons):,}-{max(len(ds.y[h]) for h in cfg.horizons):,} windows per horizon "
              f"(Kalshi official labels {ds.official:,}, 1-minute proxy {ds.proxy:,}); stages 1-2 on the first {cfg.split:.0%}")
    rows = stage1(ds, cfg, n_dev, progress)
    if not rows:
        raise SystemExit("not enough data for stage 1: fetch more days or lower --sizes")
    sel = rows[0]
    params, fb2 = stage2(ds, cfg, sel, n_dev[sel["h"]], progress)
    res3 = stage3(ds, cfg, sel, params, n_dev[sel["h"]], progress)
    if not res3:
        raise SystemExit("not enough data for stage 3")
    h, d, s, m = sel["h"], sel["direction"], sel["size"], sel["model"]
    X, Y = ds.X[h], target(ds.y[h], d)
    final = _fit(m, params, X[-s:], Y[-s:], cfg.seed)  # most recent s windows, for live use
    report = {"stage1_top": rows[:20], "selected": sel, "stage2_best_fbeta": fb2, "params": params,
              "stage3": res3, "train_config": asdict(cfg), "labels": {"official": ds.official, "proxy": ds.proxy}}
    return TAArtifact(final, m, params, d, h, s, tuple(res3["platt"]), FEATURES, report)


# --------------------------------------------------------------------------
# Live: bars from Coinbase REST, one decision per window at minute h
# --------------------------------------------------------------------------


class TAStrategy:
    """Keeps 1-minute Coinbase candles up to date and gives the live engine a
    probability for the current window at the artifact's minute (once)."""

    name = "ta"

    def __init__(self, art: TAArtifact, clock, recorder=None, fetch: Optional[Callable] = None,
                 product: str = "BTC-USD", history_min: int = 1500) -> None:
        self.art, self.clock, self.rec = art, clock, recorder
        self.fetch = fetch
        self.product = product
        self.history_min = history_min
        self.bars: Dict[int, tuple] = {}
        self.p_cache: Dict[int, Optional[Tuple[float, int]]] = {}
        self.errors = 0
        self.last_error = ""
        self.fetched_to = 0

    async def _get(self, start_ns: int, end_ns: int) -> None:
        url = COINBASE_CANDLES.format(product=self.product) + f"?granularity=60&start={_iso(start_ns)}&end={_iso(end_ns)}"
        if self.fetch is None:
            from .live_feed import fetch_text

            text = await fetch_text(url, timeout=8.0)
        else:
            text = await self.fetch(url)
        if self.rec is not None:
            from .live_feed import RawMsg, next_seq

            self.rec.raw(RawMsg(self.clock.now_ns(), "coinbase_rest", "cbk", text, next_seq()))
        self.bars.update(parse_candles(json.loads(text)))

    async def run(self, stop: asyncio.Event) -> None:
        now = self.clock.now_ns()
        t = now - now % NS_MIN - self.history_min * NS_MIN
        while t < now and not stop.is_set():  # history for the indicators
            try:
                await self._get(t, min(t + 299 * NS_MIN, now))
                t += 300 * NS_MIN
            except Exception as e:  # noqa: BLE001
                self.errors += 1
                self.last_error = f"{type(e).__name__}: {e}"[:200]
                await asyncio.sleep(2.0)
        while not stop.is_set():
            now = self.clock.now_ns()
            need = now - now % NS_MIN - NS_MIN  # the minute that just closed
            if need not in self.bars and need > self.fetched_to:
                # everything missing since the last bar we hold (a stall or sleep longer
                # than a few minutes must not leave holes the indicators would carry over)
                lo = max(self.bars) + NS_MIN if self.bars else need - self.history_min * NS_MIN
                lo = max(lo, need - self.history_min * NS_MIN, self.fetched_to + NS_MIN)
                try:
                    while lo <= need and not stop.is_set():
                        await self._get(lo, min(lo + 299 * NS_MIN, need))
                        lo += 300 * NS_MIN
                    if need in self.bars or now >= need + 3 * NS_MIN:
                        # Coinbase can publish a candle a few seconds late, so retry for a
                        # while; a minute with no trades never gets one: stop asking then
                        self.fetched_to = need
                except Exception as e:  # noqa: BLE001
                    self.errors += 1
                    self.last_error = f"{type(e).__name__}: {e}"[:200]
            for k in sorted(self.bars)[: max(0, len(self.bars) - self.history_min - 60)]:
                del self.bars[k]
            try:
                await asyncio.wait_for(stop.wait(), timeout=2.0 / max(getattr(self.clock, "speed", 1.0), 1.0))
            except asyncio.TimeoutError:
                pass

    def decision_window(self) -> Tuple[float, float]:
        """tau range (s) in which this strategy may bet: its minute, first 45 s."""
        h = self.art.h * 60.0
        return h - 45.0, h

    def p_yes(self, wid: int, strike: float, now_ns: int) -> Optional[Tuple[float, int]]:
        """(P(YES), signal) for this window at minute h, or None if not computable yet."""
        if wid in self.p_cache and self.p_cache[wid] is not None:
            return self.p_cache[wid]
        t_dec = window_end_ns(wid) - self.art.h * NS_MIN
        if now_ns < t_dec or (t_dec - NS_MIN) not in self.bars:
            return None
        start = t_dec - self.history_min * NS_MIN
        ind = indicator_frame(bars_frame(self.bars, start, t_dec))
        x = row_features(ind, t_dec, strike, self.art.h)
        if x is None or not np.isfinite(x).all():
            self.p_cache[wid] = None
            return None
        pd_, sig = self.art.p_dir(x)
        res = (pd_, sig) if self.art.direction == "up" else (1.0 - pd_, sig)
        self.p_cache[wid] = res
        for w in sorted(self.p_cache)[:-20]:
            del self.p_cache[w]
        return res

    def status(self) -> dict:
        last = max(self.bars) if self.bars else None
        return {"strategy": self.art.describe(), "h_min": self.art.h, "direction": self.art.direction,
                "bars": len(self.bars), "last_bar_ns": last, "errors": self.errors, "last_error": self.last_error,
                "oos": {k: self.art.report.get("stage3", {}).get(k) for k in ("precision", "recall", "fbeta", "brier_ta", "brier_dist_only", "n_oos")}}


def load_artifact(path: str) -> TAArtifact:
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------
# Synthetic candles (offline tests only)
# --------------------------------------------------------------------------


def synthetic_bars(days: float, seed: int = 7) -> Dict[int, tuple]:
    from .data_pipeline import SyntheticConfig, generate_synthetic

    tape = generate_synthetic(SyntheticConfig(days=days, seed=seed), progress=False)
    return bars_from_trades(tape)


def bars_from_trades(tape) -> Dict[int, tuple]:
    from .core import SPOT, Trade

    bars: Dict[int, list] = {}
    for ev in tape.iter_events():
        if isinstance(ev, Trade) and ev.venue == SPOT:
            k = ev.exch_ts - ev.exch_ts % NS_MIN
            b = bars.get(k)
            if b is None:
                bars[k] = [ev.price, ev.price, ev.price, ev.price, ev.qty]
            else:
                b[1] = max(b[1], ev.price)
                b[2] = min(b[2], ev.price)
                b[3] = ev.price
                b[4] += ev.qty
    return {k: tuple(v) for k, v in bars.items()}


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="fetch history and run the three stages")
    t.add_argument("--days", type=float, default=60.0, help="days of 1-minute history (Coinbase)")
    t.add_argument("--out", default="artifacts_ta")
    t.add_argument("--synthetic", action="store_true", help="synthetic candles, proxy labels (offline smoke test)")
    t.add_argument("--no-kalshi-labels", action="store_true", help="use 1-minute proxy labels only")
    t.add_argument("--kalshi-base", action="append", default=[])
    t.add_argument("--trials", type=int, default=TrainConfig.trials)
    t.add_argument("--sizes", default=",".join(map(str, TrainConfig.sizes)))
    t.add_argument("--test-window", type=int, default=TrainConfig.n_test)
    t.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args(argv)

    cfg = TrainConfig(trials=a.trials, sizes=tuple(int(x) for x in a.sizes.split(",")), n_sel=a.test_window,
                      n_val=a.test_window, n_test=a.test_window, models=tuple(a.models.split(",")))
    t0 = time.time()
    if a.synthetic:
        print(f"SYNTHETIC candles ({a.days:g} days): offline smoke test, not a result")
        bars, labels = synthetic_bars(a.days), {}
    else:
        end = time.time_ns()
        end -= end % NS_MIN
        start = end - int(a.days * 86400) * NS_PER_S
        print(f"fetching {a.days:g} days of Coinbase BTC-USD 1-minute candles ...", flush=True)
        bars = fetch_candles(start, end)
        labels = {} if a.no_kalshi_labels else fetch_kalshi_settled(start, end, a.kalshi_base)
    ds = build_dataset(bars, labels, cfg.horizons)
    art = train(ds, cfg)
    art.report.update(source="synthetic" if a.synthetic else "coinbase+kalshi", days=a.days,
                      trained_at=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), seconds=round(time.time() - t0, 1))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "ta_model.pkl"), "wb") as f:
        pickle.dump(art, f)
    with open(os.path.join(a.out, "ta_report.json"), "w") as f:
        json.dump(art.report, f, indent=1, default=str)
    print(f"\nselected: {art.describe()}")
    print(f"saved {a.out}/ta_model.pkl and ta_report.json ({time.time() - t0:.0f} s). "
          "The live engine runs it as a third paper strategy when this file exists.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
