"""LOB event analysis and Hawkes forecasts (Raffaelli, Cestari, Marazzina &
Formentin, "Forecasting Bitcoin price movements using multivariate Hawkes
processes and limit order book data", Decisions in Economics and Finance 49,
2026), reproduced on what this bot records from Coinbase.

    python -m btc15m.lob_hawkes --live-dir live_v2
    python -m btc15m.lob_hawkes --synthetic 0.3        # offline smoke test

Read only. It replays the recording through the same engine as the live bot
(so the events are exactly the ones the live features see) and reports:

1. LOB events (paper section 2): mid up / down (Ec+, Ec-), level-1 liquidity
   increase / decrease (El+, El-), sell / buy pressure (Es, Eb); counts and
   the time between mid changes (Table 2); transition probabilities between
   Ec, El+, El- (Fig. 2).
2. Base Imbalance BI at depth 5 (eq. 1) vs the next mid-change return: raw
   Pearson correlation and the decile-sorted correlation (Fig. 3).
3. A multivariate Hawkes process with exponential kernels fitted by least
   squares with an l1 penalty (eqs. 4-7) and FISTA, on 300 s before each test
   window; its branching ratios alpha/beta (Fig. 8).
4. Return-sign accuracy over random 2-minute test windows (section 4.2):
   - HawkesSign: P(next mid change is up) = lambda_c+ / (lambda_c+ + lambda_c-)
     at the event time, from the fitted process;
   - BI-linear: next return regressed on BI over the previous 30 minutes
     (the paper's HawkesTime uses a continuous-time output-error model, COE,
     driven by BI; this is its simplest discrete stand-in);
   - Benchmark: sign of the mean of the previous 5 returns (as in the paper).
   And the paper's no-cost trading simulation ($1,000 per trade, sign x
   return), plus the same after paying half the spread per trade.
5. What matters for the 15-minute Kalshi contract: the decile correlation of
   the new engine features (BI, Hawkes intensity imbalances) with the BTC
   return over the rest of the window, on the scored snapshots.

Simplifications, stated: one decay beta shared by all pairs, chosen from a
grid by the least-squares loss (the paper's Algorithm 1 searches beta per
pair); the LS integral is computed on a 20 ms grid; next-event direction from
the intensity ratio instead of Ogata simulation.
"""

from __future__ import annotations

import argparse
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .core import NS_PER_S, SPOT
from .state_engine import HK_TYPES, MarketState, base_imbalance, preset_config

TYPES = HK_TYPES  # ("c+", "c-", "l+", "l-", "s", "b")


# --------------------------------------------------------------------------
# Event extraction (same engine as live)
# --------------------------------------------------------------------------


def extract_events(events, cfg, venue: str = SPOT):
    """Replay events through MarketState; return the LOB event log
    [(ts_ns, codes, mid, BI_l5, half_spread_rel)] and the state."""
    st = MarketState(cfg)
    vs = st.venues[venue]
    vs.event_log = []
    out = []
    n_prev = 0
    for ev in events:
        st.on_event(ev)
        if len(vs.event_log) > n_prev:
            bi = math.nan
            if vs.book_ok:
                bp, _, ap, _ = vs.book.top(5)
                bi = base_imbalance(bp, ap, 5)
            hs = (vs.ask - vs.bid) / (vs.ask + vs.bid) if vs.tob_valid else math.nan
            for ts, codes, mid in vs.event_log[n_prev:]:
                out.append((ts, codes, mid, bi, hs))
            n_prev = len(vs.event_log)
            if n_prev > 100000:
                vs.event_log.clear()
                n_prev = 0
    return out


# --------------------------------------------------------------------------
# Multivariate Hawkes process: exponential kernels, LS + l1, FISTA
# --------------------------------------------------------------------------


def _decayed(times_by_type: List[np.ndarray], grid: np.ndarray, beta: float) -> np.ndarray:
    """g_i(t) = sum_{t_k^i < t} exp(-beta (t - t_k)) on ``grid`` (seconds)."""
    G = np.zeros((len(times_by_type), len(grid)))
    for i, tk in enumerate(times_by_type):
        if len(tk) == 0:
            continue
        # S_m = sum_{k <= m} exp(-beta (t_m - t_k)) by recursion (stable), then
        # g(t) = exp(-beta (t - t_m)) S_m for the last event t_m < t
        S = np.empty(len(tk))
        acc, prev = 0.0, None
        for m, x in enumerate(tk):
            acc = 1.0 + (acc * math.exp(-beta * (x - prev)) if prev is not None else 0.0)
            S[m], prev = acc, x
        idx = np.searchsorted(tk, grid, side="left") - 1
        ok = idx >= 0
        G[i, ok] = S[idx[ok]] * np.exp(-beta * (grid[ok] - tk[idx[ok]]))
    return G


def fit_mhp(times_by_type: List[np.ndarray], T: float, betas: Sequence[float] = (0.5, 1.0, 2.0, 5.0, 10.0),
            l1: float = 1e-3, dt: float = 0.02, iters: int = 300):
    """Least-squares MHP (Bacry et al. 2020) with a shared decay beta from a grid.
    Returns (mu[J], alpha[J,J], beta, loss); alpha[j, i] = effect of type i on j."""
    J = len(times_by_type)
    grid = np.arange(0.0, T, dt) + dt / 2
    best = None
    for beta in betas:
        Gg = _decayed(times_by_type, grid, beta)  # (J, n)
        X = np.vstack([np.ones(len(grid)), Gg])  # (J+1, n)
        H = X @ X.T * dt / T  # (1/T) int x x^T
        mus, alphas, loss = np.zeros(J), np.zeros((J, J)), 0.0
        L = 2.0 * np.linalg.eigvalsh(H).max() + 1e-12
        for j in range(J):
            tj = times_by_type[j]
            if len(tj) == 0:
                continue
            Ge = _decayed(times_by_type, tj, beta)
            h = np.concatenate([[len(tj)], Ge.sum(axis=1)]) / T  # (1/T) sum_k x(t_k-)
            th = np.zeros(J + 1)
            th[0] = len(tj) / T
            z, tk = th.copy(), 1.0
            for _ in range(iters):  # FISTA, projected on theta >= 0, l1 on alpha
                grad = 2.0 * (H @ z) - 2.0 * h
                new = z - grad / L
                new[1:] -= l1 / L
                new = np.maximum(new, 0.0)
                t2 = 0.5 * (1 + math.sqrt(1 + 4 * tk * tk))
                z = new + ((tk - 1) / t2) * (new - th)
                th, tk = new, t2
            loss += float(th @ H @ th - 2 * th @ h + l1 * th[1:].sum())
            mus[j], alphas[j] = th[0], th[1:]
        if best is None or loss < best[3]:
            best = (mus, alphas, beta, loss)
    return best


def intensity(mu, alpha, beta, times_by_type: List[np.ndarray], t: float) -> np.ndarray:
    """lambda_j(t) from events strictly before t."""
    g = np.array([np.exp(-beta * (t - tk[tk < t])).sum() if len(tk) else 0.0 for tk in times_by_type])
    return mu + alpha @ g


# --------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------


def decile_pcc(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, int]:
    """(raw Pearson, Pearson of decile means, n) as in Goldstein et al. / Fig. 3."""
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 50 or np.std(x) == 0 or np.std(y) == 0:
        return math.nan, math.nan, int(len(x))
    raw = float(np.corrcoef(x, y)[0, 1])
    order = np.argsort(x, kind="stable")
    parts = np.array_split(order, 10)
    mx = np.array([x[p].mean() for p in parts])
    my = np.array([y[p].mean() for p in parts])
    dec = float(np.corrcoef(mx, my)[0, 1]) if np.std(mx) > 0 and np.std(my) > 0 else math.nan
    return raw, dec, int(len(x))


def analyse(ev, rng_seed: int = 7, n_scen: int = 50, train_s: float = 300.0, test_s: float = 120.0,
            bi_train_s: float = 1800.0, progress: bool = True) -> dict:
    ts = np.array([e[0] for e in ev], dtype=np.int64)
    t = (ts - ts[0]) / NS_PER_S
    codes = [e[1] for e in ev]
    mid = np.array([e[2] for e in ev])
    bi = np.array([e[3] for e in ev])
    hs = np.array([e[4] for e in ev])
    rep: dict = {"n_events": len(ev), "span_s": float(t[-1]) if len(t) else 0.0}
    counts = {k: int(sum(k in c for c in codes)) for k in TYPES}
    rep["counts"] = counts
    is_c = np.array([("c+" in c) or ("c-" in c) for c in codes])
    tc = t[is_c]
    if len(tc) > 2:
        d = np.diff(tc)
        rep["mid_change_gaps_s"] = {"count": int(len(d)), "mean": float(d.mean()), "std": float(d.std()),
                                    "p25": float(np.percentile(d, 25)), "p50": float(np.percentile(d, 50)),
                                    "p75": float(np.percentile(d, 75)), "max": float(d.max())}
    # transition matrix among Ec, El+, El-
    lab = []
    for c in codes:
        if "c+" in c or "c-" in c:
            lab.append(0)
        elif "l+" in c:
            lab.append(1)
        elif "l-" in c:
            lab.append(2)
    M = np.zeros((3, 3))
    for a, b in zip(lab[:-1], lab[1:]):
        M[a, b] += 1
    rep["transition"] = (M / np.maximum(M.sum(axis=1, keepdims=True), 1)).round(3).tolist()
    # BI vs next mid-change return
    mc, bic, hsc, tcc = mid[is_c], bi[is_c], hs[is_c], t[is_c]
    R = np.full(len(mc), np.nan)
    R[:-1] = (mc[1:] - mc[:-1]) / mc[:-1]
    raw, dec, n = decile_pcc(bic, R)
    rep["bi_vs_next_return"] = {"pcc": raw, "decile_pcc": dec, "n": n}
    # scenarios: 2-min tests after a 300 s Hawkes training (and 30 min for BI)
    rng = np.random.default_rng(rng_seed)
    lo, hi = max(train_s, bi_train_s), (t[-1] - test_s) if len(t) else 0.0
    starts = np.sort(rng.uniform(lo, hi, n_scen)) if hi > lo else np.array([])
    acc = {"hawkes_sign": [], "bi_linear": [], "benchmark_ma5": []}
    pnl = {k: [] for k in acc}
    pnl_cost = {k: [] for k in acc}
    br = []
    for s0 in starts:
        tr = (t >= s0 - train_s) & (t < s0)
        tbt = [t[tr & np.array([k in c for c in codes])] - (s0 - train_s) for k in TYPES]
        if sum(len(x) for x in tbt) < 30:
            continue
        mu, al, beta, _ = fit_mhp(tbt, train_s)
        br.append(al / beta)
        # BI-linear fit on the previous 30 minutes of mid changes
        m_tr = (tcc >= s0 - bi_train_s) & (tcc < s0) & np.isfinite(bic) & np.isfinite(R)
        coef = None
        if m_tr.sum() > 30 and np.std(bic[m_tr]) > 0:
            xb, yb = bic[m_tr], R[m_tr]
            slope = float(np.cov(xb, yb, bias=True)[0, 1] / np.var(xb))
            coef = (slope, float(yb.mean() - slope * xb.mean()))
        test = np.where((tcc >= s0) & (tcc < s0 + test_s) & np.isfinite(R))[0]
        if len(test) < 5:
            continue
        hist_all = [t[np.array([k in c for c in codes])] for k in TYPES]
        preds = {k: [] for k in acc}
        for k in test:
            tk = tcc[k]
            lam = intensity(mu, al, beta, [h[(h >= s0 - train_s) & (h < tk)] - (s0 - train_s) for h in hist_all], tk - (s0 - train_s))
            preds["hawkes_sign"].append(1 if lam[0] >= lam[1] else -1)
            b = bic[k]
            preds["bi_linear"].append(int(np.sign(np.polyval(coef, b))) or 1 if coef is not None and np.isfinite(b) else 0)
            past = R[max(0, k - 5):k]
            past = past[np.isfinite(past)]
            preds["benchmark_ma5"].append(int(np.sign(past.mean())) if len(past) else 0)
        rr = R[test]
        sgn = np.sign(rr)
        for name, p in preds.items():
            p = np.array(p)
            ok = p != 0
            if ok.sum() == 0:
                continue
            acc[name].append(float((p[ok] == sgn[ok]).mean()))
            pnl[name].append(float((1000.0 * p[ok] * rr[ok]).sum()))
            pnl_cost[name].append(float((1000.0 * (p[ok] * rr[ok] - hsc[test][ok])).sum()))
    rep["scenarios"] = len(acc["hawkes_sign"])
    rep["accuracy"] = {k: {"mean": float(np.mean(v)), "median": float(np.median(v))} if v else None for k, v in acc.items()}
    rep["pnl_no_cost_per_2min"] = {k: float(np.mean(v)) if v else None for k, v in pnl.items()}
    rep["pnl_half_spread_per_2min"] = {k: float(np.mean(v)) if v else None for k, v in pnl_cost.items()}
    if br:
        rep["branching_median"] = np.median(np.array(br), axis=0).round(3).tolist()
    return rep


def window_feature_check(snaps, settles) -> Dict[str, Tuple[float, float, int]]:
    """Decile correlation of each new feature with log(S_T / S) over the rest of the window."""
    import pandas as pd

    if snaps is None or len(snaps) == 0 or settles is None or len(settles) == 0:
        return {}
    d = snaps.merge(pd.DataFrame(settles)[["window_id", "S_T"]], on="window_id", how="inner")
    d = d[(d["S"] > 0) & (d["S_T"] > 0) & (d["tau_s"] > 30)]
    fut = np.log(d["S_T"].to_numpy() / d["S"].to_numpy())
    out = {}
    for c in [c for c in d.columns if c.endswith(("bi_l5", "obi_l5")) or "_hk_" in c]:
        out[c] = decile_pcc(d[c].to_numpy(dtype=float), fut)
    return out


def print_report(rep: dict, feat: dict) -> None:
    print(f"LOB events: {rep['n_events']:,} over {rep['span_s'] / 3600:.2f} h  " +
          "  ".join(f"{k}={v:,}" for k, v in rep["counts"].items()))
    g = rep.get("mid_change_gaps_s")
    if g:
        print(f"time between mid changes (s): n={g['count']:,} mean {g['mean']:.3f} std {g['std']:.3f} "
              f"p25 {g['p25']:.3f} median {g['p50']:.3f} p75 {g['p75']:.3f} max {g['max']:.1f}")
    print("transition probabilities (rows: event now, cols: next)   Ec     El+    El-")
    for name, row in zip(("Ec ", "El+", "El-"), rep["transition"]):
        print(f"                                                   {name}  " + "  ".join(f"{x:5.2f}" for x in row))
    b = rep["bi_vs_next_return"]
    print(f"BI (depth 5) vs next mid-change return: Pearson {b['pcc']:+.3f}, decile Pearson {b['decile_pcc']:+.3f} (n={b['n']:,}); "
          "paper: -0.11 and -0.97")
    if rep.get("branching_median") is not None:
        print("median branching ratios alpha/beta (row = triggered type, col = triggering type; order " + ", ".join(TYPES) + "):")
        for name, row in zip(TYPES, rep["branching_median"]):
            print(f"  {name:>3}: " + " ".join(f"{x:5.2f}" for x in row))
    print(f"return-sign accuracy over {rep['scenarios']} random 2-minute windows (paper, BTC/USD: HawkesTime 0.67, HawkesSign 0.55):")
    for k, v in rep["accuracy"].items():
        if v:
            print(f"  {k:<14} mean {v['mean']:.3f}  median {v['median']:.3f}   "
                  f"P&L per 2 min ($1,000/trade): no cost {rep['pnl_no_cost_per_2min'][k]:+.3f}, "
                  f"paying half the spread {rep['pnl_half_spread_per_2min'][k]:+.3f}")
    if feat:
        print("\nfor the 15-minute contract: decile Pearson of each feature vs the BTC return to the window close")
        print("  (|value| near 1 with a stable sign across weeks would be worth something; this is one sample)")
        for c, (raw, dec, n) in sorted(feat.items(), key=lambda kv: -abs(kv[1][1]) if kv[1][1] == kv[1][1] else 0):
            print(f"  {c:<26} Pearson {raw:+.3f}  decile {dec:+.3f}  n={n:,}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live-dir", default="live_out")
    ap.add_argument("--synthetic", type=float, default=0.0, help="days of synthetic data instead (smoke test)")
    ap.add_argument("--scenarios", type=int, default=50)
    ap.add_argument("--max-hours", type=float, default=24.0, help="analyse at most the last N hours of events")
    a = ap.parse_args(argv)
    from .data_pipeline import SyntheticConfig, generate_synthetic, load_recorded_events, replay

    if a.synthetic:
        print(f"SYNTHETIC data ({a.synthetic:g} days): smoke test, not a result")
        cfg = preset_config("kalshi_spot")
        tape = generate_synthetic(SyntheticConfig(days=a.synthetic, seed=3), progress=False)
        events = list(tape.iter_events())
    else:
        import os

        info = os.path.join(a.live_dir, "run_info.json")
        cfg = preset_config(info if os.path.exists(info) else "kalshi_spot")
        events = list(load_recorded_events(a.live_dir))
        if not events:
            print(f"no recorded events in {a.live_dir}")
            return 1
        cut = events[-1].ts - int(a.max_hours * 3600) * NS_PER_S
        events = [e for e in events if e.ts >= cut]
    print(f"replaying {len(events):,} events ...", flush=True)
    ev = extract_events(events, cfg)
    if len(ev) < 1000:
        print(f"only {len(ev)} LOB events: record longer (needs the Coinbase order book)")
        return 1
    rep = analyse(ev, n_scen=a.scenarios)
    snaps, settles = replay(iter(events), cfg, 5.0)
    print_report(rep, window_feature_check(snaps, settles.to_dict("records") if len(settles) else []))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
