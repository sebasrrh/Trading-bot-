"""Synthetic regime generator, event tapes, replay and leak-free dataset build.

Pipeline
--------
events (synthetic tape | recorded raw files)
   -> replay(): MarketState + SnapshotScheduler (the same objects the live engine
      uses), snapshot every ``cadence_s`` on an epoch-aligned grid. A snapshot at
      t sees exactly the events with arrival time < t (strict backward as-of).
   -> build_dataset(): join settlement outcomes by window id, add *label-side*
      forward targets (forward realised variance for HAR fitting, next-snapshot
      mid change for the Stoikov micro-price). Label-side columns are prefixed
      ``fwd_`` / ``y`` and are never model inputs.

Synthetic market
----------------
A 1-second discrete-time model of a perp (price-discovery venue) and a spot
venue (settlement venue, lagging the perp, with an OU basis), switching between
three latent regimes on a Markov chain:

* calm     – mean-reverting book pressure, balanced flow, tight spread, deep book,
             mild self-excitation.  Book imbalance predicts the next few seconds.
* informed – a persistent hidden direction d=+/-1 tilts aggressor flow (VPIN up,
             OFI and signed volume persistent), Kyle impact turns that flow into a
             drift the diffusion prior does not know about; book thins.
* jump     – liquidation cascades: strongly self-exciting (Hawkes) one-sided
             bursts, compound-Poisson jumps (skewed in the cascade direction),
             wide spreads, thin book.

Trades of step i happen in (t_{i-1}, t_i) against the book of step i-1 and their
impact is in the book at t_i.  The generator is a plumbing/identification test
bed: it has real, known structure for the features to find, but results on it
are not evidence of edge on a real market.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .core import (
    BBO,
    NS_PER_S,
    PERP,
    SPOT,
    WINDOW_S,
    BookSnapshot,
    MarkFunding,
    OpenInterest,
    Trade,
    parse_utc,
)
from .state_engine import EngineConfig, MarketState, SnapshotScheduler, preset_config

VENUES = (SPOT, PERP)
REGIME_NAMES = ("calm", "informed", "jump")

# ---------------------------------------------------------------------------
# Synthetic generator
# ---------------------------------------------------------------------------


@dataclass
class RegimeSpec:
    name: str
    mean_duration_s: float
    sigma_bps: float  # exogenous diffusion, bps per sqrt(second)
    base_rate: float  # perp trades / s / side (before excitation)
    kyle_bps_per_musd: float  # permanent impact per $1M signed notional
    informed_bias: float  # aggressor tilt toward hidden direction
    spread_ticks: Tuple[int, int]
    depth_btc: float  # mean top-level size (spot)
    hawkes_alpha: float  # branching ratio of the self-exciting flow
    hawkes_beta: float  # kernel decay (1/s)
    jump_rate: float  # jumps / s
    jump_mean_bps: float
    jump_sd_bps: float
    pressure_bias: float  # mean book pressure toward hidden direction
    liq_trades: int  # extra aggressive trades fired with a jump


def default_regimes() -> Tuple[RegimeSpec, ...]:
    return (
        RegimeSpec("calm", 2400, 0.55, 1.2, 10.0, 0.0, (1, 2), 3.0, 0.30, 1.0, 0.0, 0.0, 0.0, 0.0, 0),
        RegimeSpec("informed", 600, 0.70, 2.0, 16.0, 0.14, (1, 3), 1.8, 0.40, 1.0, 0.0, 0.0, 0.0, 0.35, 0),
        RegimeSpec("jump", 300, 1.80, 3.0, 25.0, 0.08, (3, 12), 0.8, 0.70, 1.2, 1 / 45, 12.0, 6.0, 0.20, 25),
    )


DEFAULT_TRANSITIONS = np.array([[0.0, 0.6, 0.4], [0.8, 0.0, 0.2], [0.7, 0.3, 0.0]])


@dataclass
class SyntheticConfig:
    days: float = 5.0
    start_utc: str = "2026-01-05T00:00:00Z"
    seed: int = 7
    s0: float = 60000.0
    tick: float = 1.0
    n_levels: int = 10
    spot_lag_steps: int = 1
    spot_flow_share: float = 0.45
    mean_trade_btc: float = 0.06
    basis_mean_bps: float = 3.0
    basis_sd_bps: float = 1.5
    basis_half_life_s: float = 600.0
    pressure_kappa: float = 0.2
    pressure_vol: float = 0.25
    pressure_drift_bps: float = 0.12
    latency_ms_median: float = 20.0
    latency_sigma: float = 0.5
    oi0: float = 80000.0
    regimes: Tuple[RegimeSpec, ...] = field(default_factory=default_regimes)
    transitions: np.ndarray = field(default_factory=lambda: DEFAULT_TRANSITIONS.copy())


class EventTape:
    """Columnar event storage; ``iter_events`` yields normalised events in
    arrival order without materialising millions of Python objects at once."""

    KINDS = ("l2", "bbo", "mark", "oi", "trade")  # tie-break order at equal ts

    def __init__(self, tables: Dict[str, Dict[str, np.ndarray]], regime_ts: np.ndarray, regime: np.ndarray, direction: np.ndarray) -> None:
        self.tables = tables
        self.regime_ts = regime_ts
        self.regime = regime
        self.direction = direction

    def __len__(self) -> int:
        return int(sum(len(t["ts"]) for t in self.tables.values()))

    def regime_frame(self) -> pd.DataFrame:
        return pd.DataFrame({"ts": self.regime_ts, "regime": self.regime, "direction": self.direction})

    def iter_events(self, chunk: int = 200_000) -> Iterator:
        kinds = [k for k in self.KINDS if k in self.tables]
        ts_all = np.concatenate([self.tables[k]["ts"] for k in kinds])
        kind_all = np.concatenate([np.full(len(self.tables[k]["ts"]), j, dtype=np.int8) for j, k in enumerate(kinds)])
        idx_all = np.concatenate([np.arange(len(self.tables[k]["ts"])) for k in kinds])
        order = np.lexsort((kind_all, ts_all))
        T = self.tables
        for c0 in range(0, len(order), chunk):
            sel = order[c0 : c0 + chunk]
            ks = kind_all[sel]
            ids = idx_all[sel]
            # per-kind lazy column extraction for this chunk
            cache: Dict[int, Dict[int, int]] = {}
            cols: Dict[int, Dict[str, list]] = {}
            for j, k in enumerate(kinds):
                m = ks == j
                if not m.any():
                    continue
                rows = ids[m]
                cache[j] = {int(r): n for n, r in enumerate(rows.tolist())}
                tab = T[k]
                cols[j] = {name: (arr[rows].tolist()) for name, arr in tab.items()}
            for j, i in zip(ks.tolist(), ids.tolist()):
                n = cache[j][i]
                c = cols[j]
                k = kinds[j]
                if k == "trade":
                    yield Trade(c["ts"][n], c["exch_ts"][n], VENUES[c["venue"][n]], c["price"][n], c["qty"][n], bool(c["bim"][n]), c["count"][n])
                elif k == "l2":
                    bids = tuple(zip(c["bid_px"][n], c["bid_qty"][n]))
                    asks = tuple(zip(c["ask_px"][n], c["ask_qty"][n]))
                    yield BookSnapshot(c["ts"][n], c["exch_ts"][n], SPOT, bids, asks, -1, True)
                elif k == "bbo":
                    yield BBO(c["ts"][n], c["exch_ts"][n], PERP, c["bid"][n], c["bq"][n], c["ask"][n], c["aq"][n])
                elif k == "mark":
                    yield MarkFunding(c["ts"][n], c["exch_ts"][n], PERP, c["mark"][n], c["index"][n], c["funding"][n])
                elif k == "oi":
                    yield OpenInterest(c["ts"][n], c["exch_ts"][n], PERP, c["oi"][n])


def _regime_path(cfg: SyntheticConfig, n: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    reg = np.empty(n, dtype=np.int8)
    dirs = np.empty(n, dtype=np.int8)
    i, r = 0, 0
    while i < n:
        spec = cfg.regimes[r]
        dur = max(30, int(rng.exponential(spec.mean_duration_s)))
        if spec.name == "jump":
            d = -1 if rng.random() < 0.65 else 1  # cascades skew down
        else:
            d = 1 if rng.random() < 0.5 else -1
        reg[i : i + dur] = r
        dirs[i : i + dur] = d
        i += dur
        r = int(rng.choice(len(cfg.regimes), p=cfg.transitions[r]))
    return reg, dirs


def generate_synthetic(cfg: SyntheticConfig = SyntheticConfig(), progress: bool = False) -> EventTape:
    """Simulate ``cfg.days`` of spot L2 + trades and perp BBO + trades + mark/OI."""
    rng = np.random.default_rng(cfg.seed)
    dt = 1.0
    n = int(cfg.days * 86400)
    t0 = parse_utc(cfg.start_utc)
    step_ns = NS_PER_S
    reg, dirs = _regime_path(cfg, n, rng)
    specs = cfg.regimes
    N1, N2, N4 = rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)
    U1, U2 = rng.random(n), rng.random(n)

    lp = math.log(cfg.s0)
    lp_perp = np.empty(n)
    nb_a = np.zeros(n, dtype=np.int64)
    ns_a = np.zeros(n, dtype=np.int64)
    vb_a = np.zeros(n)
    vs_a = np.zeros(n)
    u_a = np.empty(n)
    eb = es = 0.0
    u = 0.0
    sq = math.sqrt(dt)
    decs = [math.exp(-s.hawkes_beta * dt) for s in specs]
    pois = rng.poisson
    gam = rng.gamma
    ms = cfg.mean_trade_btc
    kap, pvol, pdrift = cfg.pressure_kappa, cfg.pressure_vol, cfg.pressure_drift_bps
    t_start = time.time()
    for i in range(n):
        r = reg[i]
        s = specs[r]
        d = dirs[i]
        dec = decs[r]
        eb *= dec
        es *= dec
        bias = s.informed_bias * d
        rb = s.base_rate * (1.0 + bias + 0.3 * u) + eb
        rs = s.base_rate * (1.0 - bias - 0.3 * u) + es
        nb = pois(rb * dt) if rb > 0 else 0
        ns = pois(rs * dt) if rs > 0 else 0
        J = 0.0
        if s.jump_rate > 0 and U1[i] < s.jump_rate * dt:
            sgn = d if U2[i] < 0.8 else -d
            J = sgn * (s.jump_mean_bps + s.jump_sd_bps * abs(N4[i]))
            if sgn < 0:
                ns += s.liq_trades
            else:
                nb += s.liq_trades
        vb = gam(nb, ms) if nb > 0 else 0.0
        vs = gam(ns, ms) if ns > 0 else 0.0
        k = s.hawkes_alpha * s.hawkes_beta
        eb += k * nb
        es += k * ns
        sn = (vb - vs) * math.exp(lp) / 1e6
        u += kap * (s.pressure_bias * d - u) * dt + pvol * sq * N2[i]
        u = -0.9 if u < -0.9 else (0.9 if u > 0.9 else u)
        lp += (s.kyle_bps_per_musd * sn + s.sigma_bps * sq * N1[i] + pdrift * u * dt + J) * 1e-4
        lp_perp[i] = lp
        nb_a[i], ns_a[i], vb_a[i], vs_a[i], u_a[i] = nb, ns, vb, vs, u
        if progress and i and i % 86400 == 0:
            print(f"  synthetic day {i // 86400}/{cfg.days:g}  ({time.time() - t_start:.1f}s)", flush=True)

    # ---- spot = lagged perp minus OU basis ----
    a = math.exp(-math.log(2) / cfg.basis_half_life_s)
    eps = rng.standard_normal(n) * cfg.basis_sd_bps * math.sqrt(1 - a * a)
    basis = cfg.basis_mean_bps + lfilter([1.0], [1.0, -a], eps)
    lag = cfg.spot_lag_steps
    lp_spot = np.empty(n)
    lp_spot[lag:] = lp_perp[:-lag]
    lp_spot[:lag] = lp_perp[0]
    lp_spot -= basis * 1e-4

    tick, L = cfg.tick, cfg.n_levels
    lo = np.array([s.spread_ticks[0] for s in specs])[reg]
    hi = np.array([s.spread_ticks[1] for s in specs])[reg]
    spread_t = rng.integers(lo, hi + 1)
    depth = np.array([s.depth_btc for s in specs])[reg]

    def book(lpx: np.ndarray, sp_ticks: np.ndarray, dep: np.ndarray, levels: int):
        mid = np.exp(lpx)
        half = sp_ticks * tick / 2.0
        b1 = np.floor((mid - half) / tick) * tick
        a1 = b1 + sp_ticks * tick
        j = np.arange(levels)[None, :]
        bpx = np.round(b1[:, None] - j * tick, 1)
        apx = np.round(a1[:, None] + j * tick, 1)
        bq = dep[:, None] * (1.0 + 0.25 * j) * np.exp(0.4 * rng.standard_normal((len(mid), levels)))
        aq = dep[:, None] * (1.0 + 0.25 * j) * np.exp(0.4 * rng.standard_normal((len(mid), levels)))
        bq[:, 0] = dep * (1.0 + u_a) * np.exp(0.3 * rng.standard_normal(len(mid)))
        aq[:, 0] = dep * (1.0 - u_a) * np.exp(0.3 * rng.standard_normal(len(mid)))
        return bpx, np.round(bq, 4) + 1e-4, apx, np.round(aq, 4) + 1e-4

    s_bpx, s_bq, s_apx, s_aq = book(lp_spot, spread_t, depth, L)
    p_sp = np.maximum(1, spread_t // 2)
    p_bpx, p_bq, p_apx, p_aq = book(lp_perp, p_sp, depth * 3.0, 1)

    ts_step = t0 + np.arange(n, dtype=np.int64) * step_ns

    def lat(m: int) -> np.ndarray:
        return (rng.lognormal(math.log(cfg.latency_ms_median), cfg.latency_sigma, m) * 1e6).astype(np.int64)

    # ---- trades ----
    nbs = rng.binomial(np.r_[np.zeros(lag, dtype=np.int64), nb_a[:-lag]], cfg.spot_flow_share) + rng.poisson(0.1, n)
    nss = rng.binomial(np.r_[np.zeros(lag, dtype=np.int64), ns_a[:-lag]], cfg.spot_flow_share) + rng.poisson(0.1, n)
    tr: Dict[str, list] = {k: [] for k in ("exch_ts", "venue", "price", "qty", "bim", "count")}

    def add_trades(counts: np.ndarray, vols: Optional[np.ndarray], prices: np.ndarray, venue: int, bim: bool) -> None:
        idx = np.nonzero(counts[1:] > 0)[0] + 1
        if vols is None:
            q = rng.gamma(counts[idx], ms)
        else:
            q = vols[idx]
        ex = ts_step[idx - 1] + (rng.random(len(idx)) * step_ns).astype(np.int64)
        tr["exch_ts"].append(ex)
        tr["venue"].append(np.full(len(idx), venue, dtype=np.int8))
        tr["price"].append(prices[idx - 1])
        tr["qty"].append(np.round(q, 4) + 1e-4)
        tr["bim"].append(np.full(len(idx), bim))
        tr["count"].append(counts[idx].astype(np.int64))

    add_trades(nb_a, vb_a, p_apx[:, 0], 1, False)
    add_trades(ns_a, vs_a, p_bpx[:, 0], 1, True)
    add_trades(nbs, None, s_apx[:, 0], 0, False)
    add_trades(nss, None, s_bpx[:, 0], 0, True)
    trades = {k: np.concatenate(v) for k, v in tr.items()}
    trades["ts"] = trades["exch_ts"] + lat(len(trades["exch_ts"]))

    # ---- book / bbo / mark / OI ----
    l2 = {"exch_ts": ts_step, "ts": ts_step + lat(n), "bid_px": s_bpx, "bid_qty": s_bq, "ask_px": s_apx, "ask_qty": s_aq}
    bbo = {"exch_ts": ts_step, "ts": ts_step + lat(n), "bid": p_bpx[:, 0], "bq": p_bq[:, 0], "ask": p_apx[:, 0], "aq": p_aq[:, 0]}
    funding = np.clip(1e-4 + (basis - cfg.basis_mean_bps) * 2e-5, -0.0075, 0.0075)
    mark = {"exch_ts": ts_step, "ts": ts_step + lat(n), "mark": np.exp(lp_perp), "index": np.exp(lp_spot), "funding": funding}
    flow = vb_a + vs_a
    doi = np.where(reg == 1, 0.25 * flow, 0.0) - np.where(reg == 2, 0.35 * flow, 0.0) + rng.normal(0, 0.05, n)
    oi_path = cfg.oi0 + np.cumsum(doi)
    oi_idx = np.arange(0, n, 10)
    oi = {"exch_ts": ts_step[oi_idx], "ts": ts_step[oi_idx] + lat(len(oi_idx)), "oi": np.round(oi_path[oi_idx], 3)}
    tables = {"trade": trades, "l2": l2, "bbo": bbo, "mark": mark, "oi": oi}
    return EventTape(tables, ts_step, reg, dirs)


# ---------------------------------------------------------------------------
# Replay + dataset
# ---------------------------------------------------------------------------


def replay(
    events: Iterable,
    cfg: EngineConfig,
    cadence_s: float = 5.0,
    progress: bool = False,
    state: Optional[MarketState] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run events through MarketState and snapshot on the epoch grid."""
    st = state or MarketState(cfg)
    sched = SnapshotScheduler(cadence_s)
    rows: List[dict] = []
    settles: List[dict] = []
    t_wall = time.time()
    n = 0
    for ev in events:
        due = sched.due(ev.ts)
        if due:
            for t in due:
                st.on_time(t)
                rows.append(st.snapshot(t))
            if st.strikes.out:
                settles.extend(st.strikes.drain())
        st.on_event(ev)
        n += 1
        if progress and n % 500_000 == 0:
            print(f"  replay {n:,} events, {len(rows):,} snapshots ({time.time() - t_wall:.1f}s)", flush=True)
    if sched.next is not None:
        st.on_time(sched.next + int(1e12))
        settles.extend(st.strikes.drain())
    return pd.DataFrame(rows), pd.DataFrame(settles)


def asof_join(left: pd.DataFrame, right: pd.DataFrame, on: str = "ts", by: Optional[str] = None, strict: bool = True) -> pd.DataFrame:
    """Strict backward as-of join: each left row gets the last right row with
    ``right.on < left.on`` (``<=`` if not strict). Never looks forward."""
    l = left.sort_values(on)
    r = right.sort_values(on)
    return pd.merge_asof(l, r, on=on, by=by, direction="backward", allow_exact_matches=not strict)


def build_dataset(snaps: pd.DataFrame, settles: pd.DataFrame, regime: Optional[pd.DataFrame] = None, fwd_rv_s: float = WINDOW_S) -> pd.DataFrame:
    """Attach labels and label-side forward targets to snapshots.

    * ``y``            1{S_T >= K} from the settlement tracker (exchange-time close)
    * ``fwd_rv``       realised variance rate (per s) of the snapshot-grid mid over
                       (t, t + fwd_rv_s] — HAR-RV target, label side only
    * ``fwd_dmid_spr`` next-snapshot mid change in spreads — Stoikov target
    """
    df = snaps.sort_values("ts").reset_index(drop=True)
    if len(settles):
        df = df.merge(settles[["window_id", "K_settle", "S_T", "y"]], on="window_id", how="left")
    else:
        df["K_settle"] = df["S_T"] = df["y"] = np.nan
    ts = df["ts"].to_numpy(np.int64)
    lm = np.log(df["S"].to_numpy(np.float64))
    r = np.diff(lm, prepend=lm[0])
    r[~np.isfinite(r)] = 0.0
    cs = np.cumsum(r * r)
    j = np.searchsorted(ts, ts + int(fwd_rv_s * NS_PER_S), side="right") - 1
    span = (ts[j] - ts) / NS_PER_S
    fwd = (cs[j] - cs) / fwd_rv_s
    fwd[span < fwd_rv_s * 0.98] = np.nan
    df["fwd_rv"] = fwd
    S = df["S"].to_numpy()
    spread_px = S * df["spot_spread_bps"].to_numpy() * 1e-4
    nxt = np.r_[S[1:], np.nan]
    gap_ok = np.r_[np.diff(ts) <= 2 * np.median(np.diff(ts)) if len(ts) > 1 else [], False]
    df["fwd_dmid_spr"] = np.where(gap_ok & (spread_px > 0), (nxt - S) / spread_px, np.nan)
    if regime is not None:
        df = asof_join(df, regime, on="ts", strict=False)
    df["label_ok"] = (df["y"].notna() & (np.abs(df["K"] - df["K_settle"]) < 1e-9)).astype(np.int8)
    return df


def load_recorded_events(root: str) -> Iterator:
    """Normalised events from recorder raw files (exact live message stream)."""
    from .live_feed import normalize_raw
    from .recorder import iter_raw_records

    for rec in iter_raw_records(root):
        yield from normalize_raw(rec)


def make_synthetic_dataset(days: float = 5.0, seed: int = 7, cadence_s: float = 5.0, progress: bool = True,
                           preset: str = "synthetic") -> Tuple[pd.DataFrame, EventTape, EngineConfig]:
    """``preset='synthetic_spot'`` replays only the spot venue (the engine
    ignores perp events), for spot-only live feeds such as Coinbase/Bitstamp."""
    cfg = preset_config(preset)
    t = time.time()
    tape = generate_synthetic(SyntheticConfig(days=days, seed=seed), progress=progress)
    if progress:
        print(f"generated {len(tape):,} events over {days:g} days in {time.time() - t:.1f}s", flush=True)
    t = time.time()
    snaps, settles = replay(tape.iter_events(), cfg, cadence_s, progress=progress)
    if progress:
        print(f"replayed into {len(snaps):,} snapshots / {len(settles):,} settlements in {time.time() - t:.1f}s", flush=True)
    df = build_dataset(snaps, settles, tape.regime_frame())
    return df, tape, cfg


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Build a labelled dataset from synthetic or recorded data")
    ap.add_argument("--days", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cadence", type=float, default=5.0)
    ap.add_argument("--recorded", help="recorder root to replay instead of synthetic data")
    ap.add_argument("--preset", default="binance", help="engine preset for --recorded")
    ap.add_argument("--out", default="artifacts/dataset.parquet")
    a = ap.parse_args(argv)
    import os

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.recorded:
        cfg = preset_config(a.preset)
        snaps, settles = replay(load_recorded_events(a.recorded), cfg, a.cadence, progress=True)
        df = build_dataset(snaps, settles)
    else:
        df, _, _ = make_synthetic_dataset(a.days, a.seed, a.cadence)
    df.to_parquet(a.out)
    print(f"wrote {len(df):,} rows x {df.shape[1]} cols -> {a.out}")


if __name__ == "__main__":
    main()
