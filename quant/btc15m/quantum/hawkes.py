"""Model E: multivariate Hawkes process by maximum likelihood (classical).

    lambda_i(t) = mu_i + sum_j alpha_ij sum_{t_k < t, type j} beta exp(-beta (t - t_k))

The kernel is normalized (integral 1), so alpha_ij is the branching ratio:
the expected number of type-i events triggered by one type-j event. The
process is stationary when the spectral radius of alpha is below 1.

Log-likelihood over [0, T]:
    log L = sum_k log lambda_{m_k}(t_k) - sum_i int_0^T lambda_i(t) dt
    int_0^T lambda_i = mu_i T + sum_j alpha_ij A_j,  A_j = sum_{t_k in j} (1 - exp(-beta (T - t_k)))
For a fixed beta, log L is a sum over target types i of terms that are
concave in (mu_i, alpha_i.) (log of a linear function minus a linear
function), so each row is a small concave problem: L-BFGS-B with exact
gradients and non-negativity bounds. beta is chosen on a grid by the total
log-likelihood. G_j(t_k) (the decayed sums just before each event) comes
from one O(N M) pass.

Event types from the bot's recordings (Coinbase):
  0 market buy, 1 market sell     trades by aggressor side
  2 limit buy,  3 limit sell      best bid / ask size increases
  4 cancel buy, 5 cancel sell     best bid / ask size decreases
Size decreases mix cancellations with executions at the touch; the feed
cannot tell them apart, so types 4-5 are "depletions", not pure cancels.

This is a classical point-process model, used as a baseline and a signal
generator next to the quantum models.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

TYPES = ("market_buy", "market_sell", "limit_buy", "limit_sell", "cancel_buy", "cancel_sell")


def decayed_at_events(times: np.ndarray, types: np.ndarray, M: int, beta: float) -> np.ndarray:
    """G (N, M): sum_{t_k < t_n, type j} beta exp(-beta (t_n - t_k)) for each event n."""
    G = np.zeros((len(times), M))
    s = np.zeros(M)
    last = times[0] if len(times) else 0.0
    for n, (t, m) in enumerate(zip(times, types)):
        s *= math.exp(-beta * (t - last))
        G[n] = s
        s[m] += beta
        last = t
    return G


def fit_mle(times: np.ndarray, types: np.ndarray, T: float, M: int = 6,
            betas: Sequence[float] = (0.1, 0.3, 1.0, 3.0, 10.0)) -> Dict:
    """Maximum-likelihood mu (M,), alpha (M, M), beta (shared). times sorted, in seconds from 0."""
    from scipy.optimize import minimize

    times = np.asarray(times, float)
    types = np.asarray(types, int)
    best = None
    for beta in betas:
        G = decayed_at_events(times, types, M, beta)
        A = np.array([np.sum(1 - np.exp(-beta * (T - times[types == j]))) for j in range(M)])
        mu = np.zeros(M)
        alpha = np.zeros((M, M))
        ll = 0.0
        for i in range(M):
            Gi = G[types == i]
            ni = len(Gi)
            if ni == 0:
                continue

            def f(v, Gi=Gi):
                lam = v[0] + Gi @ v[1:]
                lam = np.maximum(lam, 1e-300)
                val = np.sum(np.log(lam)) - v[0] * T - A @ v[1:]
                r = 1.0 / lam
                g = np.concatenate([[r.sum() - T], Gi.T @ r - A])
                return -val, -g

            v0 = np.concatenate([[0.5 * ni / T], np.full(M, 0.05)])
            r = minimize(f, v0, jac=True, method="L-BFGS-B", bounds=[(1e-10, None)] + [(0.0, None)] * M)
            mu[i], alpha[i] = r.x[0], r.x[1:]
            ll += -r.fun
        if best is None or ll > best["loglik"]:
            best = {"mu": mu, "alpha": alpha, "beta": float(beta), "loglik": float(ll)}
    best["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(best["alpha"]))))
    best["n_events"] = int(len(times))
    best["T"] = float(T)
    # Poisson benchmark (alpha = 0): how much the self-excitation explains
    counts = np.bincount(types, minlength=M)
    best["loglik_poisson"] = float(sum(c * math.log(c / T) - c for c in counts if c > 0))
    return best


def intensities_at(query: np.ndarray, times: np.ndarray, types: np.ndarray, fit: Dict) -> np.ndarray:
    """lambda (Q, M) at query times, from events strictly before each query."""
    M = len(fit["mu"])
    beta = fit["beta"]
    out = np.empty((len(query), M))
    s = np.zeros(M)
    last = times[0] if len(times) else 0.0
    k = 0
    for qi in np.argsort(query):
        tq = query[qi]
        while k < len(times) and times[k] < tq:
            s *= math.exp(-beta * (times[k] - last))
            s[types[k]] += beta
            last = times[k]
            k += 1
        out[qi] = fit["mu"] + fit["alpha"] @ (s * math.exp(-beta * (tq - last)))
    return out


def simulate(mu: np.ndarray, alpha: np.ndarray, beta: float, T: float, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Ogata thinning (tests and power checks)."""
    rng = np.random.default_rng(seed)
    M = len(mu)
    t, s = 0.0, np.zeros(M)
    ts, ty = [], []
    while True:
        lam_bar = float(np.sum(mu + alpha @ s))
        w = rng.exponential(1.0 / lam_bar)
        t += w
        if t >= T:
            break
        s *= math.exp(-beta * w)
        lam = mu + alpha @ s
        if rng.random() * lam_bar <= lam.sum():
            m = int(rng.choice(M, p=lam / lam.sum()))
            ts.append(t)
            ty.append(m)
            s[m] += beta
    return np.array(ts), np.array(ty, dtype=int)


# ---------------------------------------------------------------------------
# recordings -> typed events, and the signal study vs order-book imbalance
# ---------------------------------------------------------------------------


def typed_events(events, cfg) -> Tuple[np.ndarray, np.ndarray, int]:
    """(times in s from the first event, types, t0_ns) from recorded bot events."""
    from ..core import SPOT, Trade
    from ..lob_hawkes import extract_events

    ev = list(events)
    lob = extract_events(ev, cfg)
    ts, ty = [], []
    code = {"l+": 2, "l-": 3, "b": 4, "s": 5}
    for t, codes, _mid, _bi, _hs in lob:
        for c in codes:
            if c in code:
                ts.append(t)
                ty.append(code[c])
    last_mid = None
    mids = sorted((t, m) for t, _c, m, _b, _h in lob)
    j = 0
    for e in ev:
        if isinstance(e, Trade) and e.venue == SPOT:
            while j < len(mids) and mids[j][0] <= e.exch_ts:
                last_mid = mids[j][1]
                j += 1
            if e.buyer_is_maker is not None:
                side = 1 if e.buyer_is_maker else 0
            elif last_mid is not None:
                side = 0 if e.price >= last_mid else 1  # quote rule
            else:
                continue
            ts.append(e.exch_ts)
            ty.append(side)
    if not ts:
        return np.array([]), np.array([], dtype=int), 0
    o = np.argsort(ts, kind="stable")
    t_ns = np.asarray(ts, dtype=np.int64)[o]
    t0 = int(t_ns[0])
    return (t_ns - t0) / 1e9, np.asarray(ty, dtype=int)[o], t0


def imbalance_features(lam: np.ndarray) -> Dict[str, np.ndarray]:
    def imb(a, b):
        return (a - b) / np.maximum(a + b, 1e-12)

    return {"hk_market_imb": imb(lam[:, 0], lam[:, 1]), "hk_limit_imb": imb(lam[:, 2], lam[:, 3]),
            "hk_cancel_imb": imb(lam[:, 5], lam[:, 4]),  # ask depletion minus bid depletion: buy pressure
            "hk_total_log": np.log(lam.sum(axis=1) + 1e-12)}


def signal_study(events, cfg, horizon_s: float = 900.0, step_s: float = 60.0, train_frac: float = 0.5,
                 betas: Sequence[float] = (0.1, 0.3, 1.0, 3.0, 10.0)) -> Dict:
    """Do Hawkes intensities predict the next 15-minute return better than
    plain order-book imbalance? Fit the Hawkes process on the first part of
    the recording only; then, on the rest, compare logistic regressions on
    OBI, on the Hawkes features, and on both (walk-forward inside the test
    part; labels overlap every minute, so CIs use a block bootstrap)."""
    from sklearn.linear_model import LogisticRegression

    from ..data_pipeline import replay
    from .evaluation import block_bootstrap_ci

    ev = list(events)
    times, types, t0 = typed_events(ev, cfg)
    if len(times) < 2000:
        return {"error": f"only {len(times)} typed events: record longer"}
    T = float(times[-1])
    cut = train_frac * T
    fit = fit_mle(times[times < cut], types[times < cut], cut, betas=betas)
    snaps, _ = replay(iter(ev), cfg, step_s)
    snaps = snaps[["ts", "S", "spot_obi_l1"]].dropna().reset_index(drop=True)
    tq = (snaps["ts"].to_numpy(np.int64) - t0) / 1e9
    S = snaps["S"].to_numpy(float)
    k = int(round(horizon_s / step_s))
    R = np.full(len(S), np.nan)
    R[:-k] = np.log(S[k:] / S[:-k])
    lam = intensities_at(tq, times, types, fit)
    F = imbalance_features(lam)
    X_obi = snaps[["spot_obi_l1"]].to_numpy(float)
    X_hk = np.column_stack([F[c] for c in ("hk_market_imb", "hk_limit_imb", "hk_cancel_imb", "hk_total_log")])
    ok = np.isfinite(R) & (tq >= cut) & np.all(np.isfinite(X_hk), axis=1) & np.all(np.isfinite(X_obi), axis=1)
    idx = np.where(ok)[0]
    if len(idx) < 4 * k + 40:
        return {"fit": _pub(fit), "error": f"only {len(idx)} test rows after the Hawkes fit: record longer"}
    y = (R[idx] > 0).astype(int)
    h = len(idx) // 2
    res = {"fit": _pub(fit), "rows_test": int(len(idx) - h - k), "horizon_s": horizon_s, "step_s": step_s}
    ll = {}
    for name, X in (("obi", X_obi[idx]), ("hawkes", X_hk[idx]), ("both", np.column_stack([X_obi[idx], X_hk[idx]])),
                    ("constant", np.zeros((len(idx), 1)))):
        tr, te = np.arange(0, h - k), np.arange(h, len(idx))  # embargo of one horizon
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        if len(np.unique(y[tr])) < 2:
            return {"fit": _pub(fit), "error": "one-sided training labels"}
        m = LogisticRegression().fit((X[tr] - mu) / sd, y[tr])
        p = np.clip(m.predict_proba((X[te] - mu) / sd)[:, 1], 1e-9, 1 - 1e-9)
        ll[name] = -(y[te] * np.log(p) + (1 - y[te]) * np.log(1 - p))
        res[name] = {"log_loss": float(ll[name].mean()), "accuracy": float(np.mean((p > 0.5) == y[te]))}
    for a, b in (("hawkes", "obi"), ("both", "obi"), ("obi", "constant"), ("hawkes", "constant")):
        d = ll[b] - ll[a]
        res[f"{a}_vs_{b}"] = {"logloss_gain": float(d.mean()), "ci95": list(block_bootstrap_ci(d, k, 1000, 0))}
    res["correlations"] = {c: float(np.corrcoef(F[c][idx], R[idx])[0, 1]) for c in F} | {
        "spot_obi_l1": float(np.corrcoef(X_obi[idx, 0], R[idx])[0, 1])}
    return res


def _pub(fit: Dict) -> Dict:
    return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in fit.items()}


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    import json
    import os

    from ..data_pipeline import SyntheticConfig, generate_synthetic, load_recorded_events
    from ..state_engine import preset_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live-dir", default="live_v2")
    ap.add_argument("--synthetic", type=float, default=0.0, help="days of synthetic data (smoke test only)")
    ap.add_argument("--max-hours", type=float, default=72.0)
    ap.add_argument("--out", default="artifacts_quantum")
    a = ap.parse_args(argv)
    if a.synthetic:
        cfg = preset_config("kalshi_spot")
        events = list(generate_synthetic(SyntheticConfig(days=a.synthetic, seed=3), progress=False).iter_events())
        print("SYNTHETIC data: smoke test, not a result")
    else:
        info = os.path.join(a.live_dir, "run_info.json")
        cfg = preset_config(info if os.path.exists(info) else "kalshi_spot")
        events = list(load_recorded_events(a.live_dir))
        if not events:
            print(f"no recorded events in {a.live_dir}")
            return 1
        cut = events[-1].ts - int(a.max_hours * 3600) * 1_000_000_000
        events = [e for e in events if e.ts >= cut]
    print(f"{len(events):,} events; fitting the Hawkes process ...", flush=True)
    res = signal_study(events, cfg)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "hawkes_report.json"), "w") as f:
        json.dump(res, f, indent=1)
    if "error" in res:
        print(res["error"])
    f_ = res.get("fit", {})
    if f_:
        print(f"Hawkes MLE: beta {f_['beta']}/s, spectral radius {f_['spectral_radius']:.3f}, "
              f"log-lik {f_['loglik']:.0f} vs Poisson {f_['loglik_poisson']:.0f} ({f_['n_events']:,} events)")
        print("branching ratios alpha (row = triggered, col = trigger):", ", ".join(TYPES))
        for name, row in zip(TYPES, f_["alpha"]):
            print(f"  {name:12s} " + " ".join(f"{v:5.2f}" for v in row))
    for k in ("obi", "hawkes", "both", "constant"):
        if k in res:
            print(f"  {k:9s} log loss {res[k]['log_loss']:.4f}  accuracy {res[k]['accuracy']:.3f}")
    for k in ("hawkes_vs_obi", "both_vs_obi", "obi_vs_constant", "hawkes_vs_constant"):
        if k in res:
            ci = res[k]["ci95"]
            print(f"  {k:18s} log-loss gain {res[k]['logloss_gain']:+.4f} (95% CI {ci[0]:+.4f}, {ci[1]:+.4f})")
    print(f"report: {a.out}/hawkes_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
