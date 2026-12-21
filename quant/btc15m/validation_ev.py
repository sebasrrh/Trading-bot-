"""Leak-free validation, proper scoring rules and risk-adjusted execution.

* ``PurgedWalkForwardCV`` – folds are blocks of whole 15-minute windows. All
  snapshots of a window share one label, so a window is never split across
  train/test; ``purge`` windows before each test block are dropped (the HAR
  target looks 900 s ahead), and optional post-test training is separated by an
  ``embargo``. Inside each training fold ``ProbabilityModel`` makes its own
  purged fit / early-stopping / calibration split, so calibration is out-of-fold.
* Scoring: Brier with Murphy (1973) decomposition REL - RES + UNC, log-loss,
  ECE, AUC, window-block bootstrap CI of the log-loss improvement over the
  analytic prior, and the same metrics by volatility regime / tau bucket.
* ``DecisionEngine`` – EV against an executable market quote net of fees,
  half-spread and adverse slippage; abstains below an edge threshold; sizes with
  fractional Kelly, capped per window, with a daily drawdown halt. It is shared
  by the backtest and the live (paper) scorer.

Run end to end:  ``python -m btc15m.validation_ev --days 8``  (~5 min on 4 cores)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.metrics import roc_auc_score

from .core import NS_PER_S
from .models_calibration import CALIBRATORS, ModelConfig, ProbabilityModel, usable_mask
from .quant_indicators import fit_hawkes_exp, logit, sigmoid

# --------------------------------------------------------------------------
# Scoring rules
# --------------------------------------------------------------------------


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def murphy_decomposition(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    """Brier = REL - RES + UNC (+ within-bin residual from binning)."""
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    N = len(p)
    ob = y.mean()
    rel = res = 0.0
    for b in range(n_bins):
        m = bins == b
        nk = m.sum()
        if nk == 0:
            continue
        fk, ok = p[m].mean(), y[m].mean()
        rel += nk / N * (fk - ok) ** 2
        res += nk / N * (ok - ob) ** 2
    unc = ob * (1 - ob)
    bs = brier(p, y)
    return {"brier": bs, "reliability": rel, "resolution": res, "uncertainty": unc, "residual": bs - (rel - res + unc)}


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    out = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            out += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(out)


def score_all(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    d = murphy_decomposition(p, y)
    d["log_loss"] = log_loss(p, y)
    d["ece"] = ece(p, y)
    d["auc"] = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan")
    d["sharpness"] = float(np.std(p))
    d["n"] = int(len(p))
    return d


def reliability_table(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = bins == b
        if m.any():
            rows.append({"bin": f"[{b / n_bins:.1f},{(b + 1) / n_bins:.1f})", "n": int(m.sum()), "mean_p": p[m].mean(), "freq_y": y[m].mean()})
    return pd.DataFrame(rows)


def block_bootstrap_delta(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> Dict[str, float]:
    """Window-block bootstrap of mean log-loss(b) - log-loss(a). Negative => b better.

    Resampling whole windows respects the within-window label dependence; the
    effective sample size is the number of windows, not snapshots."""
    la = -(y * np.log(np.clip(p_a, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p_a, 1e-12, 1)))
    lb = -(y * np.log(np.clip(p_b, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p_b, 1e-12, 1)))
    d = pd.DataFrame({"g": groups, "d": lb - la}).groupby("g")["d"].agg(["sum", "count"])
    s, c = d["sum"].to_numpy(), d["count"].to_numpy()
    rng = np.random.default_rng(seed)
    G = len(s)
    idx = rng.integers(0, G, size=(n_boot, G))
    boots = s[idx].sum(1) / c[idx].sum(1)
    return {"delta": float(s.sum() / c.sum()), "ci_lo": float(np.quantile(boots, 0.025)), "ci_hi": float(np.quantile(boots, 0.975)), "windows": int(G)}


# --------------------------------------------------------------------------
# Purged walk-forward CV
# --------------------------------------------------------------------------


@dataclass
class PurgedWalkForwardCV:
    n_splits: int = 5
    purge_windows: int = 1
    embargo_windows: int = 1
    min_train_frac: float = 0.4
    expanding: bool = True
    train_after_test: bool = False  # True => also train on windows after test + embargo

    def split(self, window_ids: np.ndarray) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        u = np.unique(window_ids)
        n0 = int(self.min_train_frac * len(u))
        blocks = np.array_split(u[n0:], self.n_splits)
        for blk in blocks:
            if len(blk) == 0:
                continue
            a, b = blk[0], blk[-1]
            tr = window_ids < a - self.purge_windows
            if not self.expanding:
                tr &= window_ids >= a - self.purge_windows - n0
            if self.train_after_test:
                tr |= window_ids > b + self.embargo_windows
            te = (window_ids >= a) & (window_ids <= b)
            yield tr, te


# --------------------------------------------------------------------------
# Market quotes
# --------------------------------------------------------------------------


def diffusion_market_quote(logm, rate, tau_s, noise_logit, half_spread: float = 0.01):
    """A naive market maker: driftless lognormal digital with close-to-close RV
    (jumps not separated, no order-flow information), quoted +/- half_spread."""
    sd = np.sqrt(np.maximum(rate * np.maximum(tau_s, 1.0), 1e-14))
    p = sigmoid(logit(ndtr(logm / sd)) + noise_logit)
    bid = np.clip(p - half_spread, 0.01, 0.98)
    ask = np.clip(p + half_spread, 0.02, 0.99)
    return bid, ask


def synthetic_market_quotes(df: pd.DataFrame, seed: int = 3, noise_sd: float = 0.05, half_spread: float = 0.01) -> pd.DataFrame:
    """SYNTHETIC ONLY: executable bid/ask for the digital. On real data replace
    with recorded prediction-market / options-implied quotes."""
    rng = np.random.default_rng(seed)
    n = len(df)
    e = rng.standard_normal(n) * noise_sd
    bid, ask = diffusion_market_quote(df["logm"].to_numpy(), df["rv_3600"].to_numpy(), df["tau_s"].to_numpy(), e, half_spread)
    return pd.DataFrame({"mkt_bid": bid, "mkt_ask": ask, "p_mkt": 0.5 * (bid + ask)}, index=df.index)


# --------------------------------------------------------------------------
# Decision engine: EV filter + fractional Kelly + risk caps
# --------------------------------------------------------------------------


@dataclass
class DecisionConfig:
    edge_threshold: float = 0.02  # min net edge, probability points
    fee_model: str = "pq"  # 'pq': coef * c (1 - c) per contract (taker); 'flat': coef per contract
    taker_fee_coef: float = 0.07
    slippage: float = 0.005  # adverse slippage beyond the touch, prob points
    kelly_alpha: float = 0.25
    max_frac_per_window: float = 0.05
    daily_dd_cap: float = 0.10
    tau_min_s: float = 30.0
    tau_max_s: float = 870.0
    max_entries_per_window: int = 1
    initial_bankroll: float = 1000.0
    #: Kalshi-style fills: whole contracts, fee ceil'd to the cent per order,
    #: size capped by the contracts resting at the touch
    integer_contracts: bool = False
    fee_rounding: str = "none"  # 'none' | 'per_order_cent'
    #: take-profit pause: once the bankroll is this many dollars above its
    #: reference (the start, or the level at the last pause), no new bets for
    #: take_profit_pause_s; the reference then moves to that level (0 = off)
    take_profit_usd: float = 0.0
    take_profit_pause_s: float = 0.0
    #: what reaching the take-profit level does: 'pause' (no bets for
    #: take_profit_pause_s) or 'secure' (from then on only bets that pass
    #: secure.check, at most secure_max_frac of the bankroll per window, edge
    #: at least secure_min_edge; a losing secure bet pauses for take_profit_pause_s)
    after_target: str = "pause"
    secure_max_frac: float = 0.02
    secure_min_edge: float = 0.01


def kalshi_paper_config(**kw) -> "DecisionConfig":
    """The pre-registered paper-test rules for Kalshi KXBTC15M (see README)."""
    base = dict(edge_threshold=0.03, slippage=0.005, kelly_alpha=0.25, max_frac_per_window=0.05, daily_dd_cap=1.0,
                tau_min_s=30.0, tau_max_s=870.0, max_entries_per_window=1, initial_bankroll=1000.0,
                integer_contracts=True, fee_rounding="per_order_cent",
                take_profit_usd=150.0, take_profit_pause_s=12 * 3600.0, after_target="secure")
    base.update(kw)
    return DecisionConfig(**base)


@dataclass
class Decision:
    action: str  # 'buy_yes' | 'buy_no' | 'abstain'
    reason: str
    edge: float = float("nan")
    cost: float = float("nan")
    frac: float = 0.0
    contracts: float = 0.0
    ev: float = 0.0


class DecisionEngine:
    def __init__(self, cfg: DecisionConfig = DecisionConfig()) -> None:
        self.cfg = cfg
        self.bankroll = cfg.initial_bankroll
        self.peak = self.bankroll
        self.max_dd = 0.0
        self.day: Optional[int] = None
        self.day_start = self.bankroll
        self.halted = False
        self.open: Dict[int, List[dict]] = {}
        self.entries: Dict[int, int] = {}
        self.window_frac: Dict[int, float] = {}
        self.fills: List[dict] = []
        self.tp_ref = self.bankroll  # take-profit reference level
        self.paused_until = 0  # ns; no new bets before this
        self.secure_only = False  # after the take-profit level (after_target='secure')
        self.secure_since = 0  # ns

    def fee(self, c: float) -> float:
        if self.cfg.fee_model == "pq":
            return self.cfg.taker_fee_coef * c * (1 - c)
        return self.cfg.taker_fee_coef

    def _roll_day(self, ts: int) -> None:
        d = int(ts // (86400 * NS_PER_S))
        if d != self.day:
            self.day = d
            self.day_start = self.bankroll
            self.halted = False

    def order_fee(self, price: float, k: float) -> float:
        """Total fee for one order of k contracts at ``price``."""
        if self.cfg.fee_rounding == "per_order_cent" and self.cfg.fee_model == "pq":
            return math.ceil(round(self.cfg.taker_fee_coef * k * price * (1 - price) * 100.0, 9)) / 100.0
        return self.fee(min(price, 0.999)) * k

    def decide(self, p: float, bid: float, ask: float, tau_s: float, wid: int, ts: int, safe_mode: bool = False,
               bid_size: float = math.nan, ask_size: float = math.nan, secure=None) -> Decision:
        """``secure``: a secure.SecureCheck for this tick; only used (and then
        required) once the account is in secure-only mode."""
        c = self.cfg
        self._roll_day(ts)
        if safe_mode:
            return Decision("abstain", "safe_mode")
        if not (np.isfinite(p) and np.isfinite(bid) and np.isfinite(ask)):
            return Decision("abstain", "no_quote")
        if not (c.tau_min_s <= tau_s <= c.tau_max_s):
            return Decision("abstain", "tau_gate")
        if self.halted:
            return Decision("abstain", "daily_dd_halt")
        if ts < self.paused_until:
            return Decision("abstain", "take_profit_pause")
        if self.entries.get(wid, 0) >= c.max_entries_per_window:
            return Decision("abstain", "window_cap")
        secure_mode = self.secure_only
        if secure_mode:
            if secure is None or not secure.ok:
                return Decision("abstain", "not_secure:" + (secure.reason if secure is not None else "no_check"))
            # the conservative probability of the secure side replaces the model's
            p = secure.q if secure.side == "buy_yes" else 1.0 - secure.q
        thr = c.secure_min_edge if secure_mode else c.edge_threshold
        cy = ask + c.slippage
        cy += self.fee(min(cy, 0.999))
        cn = (1.0 - bid) + c.slippage
        cn += self.fee(min(cn, 0.999))
        ey, en = p - cy, (1.0 - p) - cn
        if secure_mode:
            yes = secure.side == "buy_yes"
        else:
            yes = ey >= en
        if yes:
            side, q, cost, edge = "buy_yes", p, cy, ey
        else:
            side, q, cost, edge = "buy_no", 1.0 - p, cn, en
        if cost >= 1.0 or edge < thr:
            return Decision("abstain", "edge_below_threshold", edge, cost)
        f_star = (q - cost) / (1.0 - cost)
        cap = min(c.max_frac_per_window, c.secure_max_frac) if secure_mode else c.max_frac_per_window
        room = cap - self.window_frac.get(wid, 0.0)
        # near-certain bets: Kelly would stake almost everything, so a flat cap
        frac = max(0.0, room if secure_mode else min(c.kelly_alpha * f_star, room))
        if frac <= 0:
            return Decision("abstain", "window_cap", edge, cost)
        stake = frac * self.bankroll
        k = stake / cost
        if c.integer_contracts or c.fee_rounding != "none":
            # buying NO at 1-bid takes the YES bid's size; YES at ask takes the NO bid's
            avail = ask_size if side == "buy_yes" else bid_size
            if avail == avail:
                k = min(k, avail)
            if c.integer_contracts:
                k = math.floor(k + 1e-9)
            if k < 1:
                return Decision("abstain", "no_depth" if avail == avail and avail < 1 else "stake_below_one_contract", edge, cost)
            px = min((ask if side == "buy_yes" else 1.0 - bid) + c.slippage, 0.999)
            cost = px + self.order_fee(px, k) / k
            edge = q - cost
            if edge < thr:
                return Decision("abstain", "edge_below_threshold", edge, cost)
            frac = k * cost / self.bankroll
        return Decision(side, "secure" if secure_mode else "edge", edge, cost, frac, k, k * edge)

    # ---- persistence (multi-week paper tests survive restarts) -------------
    def to_state(self) -> dict:
        return {"bankroll": self.bankroll, "peak": self.peak, "max_dd": self.max_dd, "day": self.day,
                "day_start": self.day_start, "halted": self.halted,
                "open": {str(k): v for k, v in self.open.items()}, "entries": {str(k): v for k, v in self.entries.items()},
                "window_frac": {str(k): v for k, v in self.window_frac.items()}, "n_fills": len(self.fills),
                "tp_ref": self.tp_ref, "paused_until": self.paused_until, "secure_only": self.secure_only,
                "secure_since": self.secure_since}

    def load_state(self, st: dict) -> None:
        self.bankroll, self.peak, self.max_dd = st["bankroll"], st["peak"], st["max_dd"]
        self.day, self.day_start, self.halted = st["day"], st["day_start"], st["halted"]
        self.open = {int(k): v for k, v in st["open"].items()}
        self.entries = {int(k): v for k, v in st["entries"].items()}
        self.window_frac = {int(k): v for k, v in st["window_frac"].items()}
        self.tp_ref = st.get("tp_ref", self.cfg.initial_bankroll)
        self.paused_until = int(st.get("paused_until", 0))
        self.secure_only = bool(st.get("secure_only", False))
        self.secure_since = int(st.get("secure_since", 0))
        if not self.secure_only and self.cfg.after_target == "secure" and self.paused_until > 0:
            # account saved under the 'pause' rule (12 h pause after the target;
            # in secure mode a pause only follows a secure loss, so secure_only is
            # already set): it reached the target, so it continues secure-only
            self.secure_only, self.secure_since, self.paused_until = True, self.paused_until, 0

    def fill(self, d: Decision, wid: int, ts: int, p: float) -> None:
        if d.action == "abstain":
            return
        self.open.setdefault(wid, []).append({"side": d.action, "cost": d.cost, "k": d.contracts, "ts": ts, "p": p, "edge": d.edge,
                                              **({"secure": True} if d.reason == "secure" else {})})
        self.entries[wid] = self.entries.get(wid, 0) + 1
        self.window_frac[wid] = self.window_frac.get(wid, 0.0) + d.frac

    def settle(self, wid: int, y: int, ts: int) -> float:
        pnl = 0.0
        secure_loss = False
        for pos in self.open.pop(wid, []):
            win = (y == 1) if pos["side"] == "buy_yes" else (y == 0)
            v = pos["k"] * ((1.0 - pos["cost"]) if win else -pos["cost"])
            pnl += v
            secure_loss |= bool(pos.get("secure")) and not win
            self.fills.append(dict(pos, window_id=wid, y=y, pnl=v))
        self.entries.pop(wid, None)
        self.window_frac.pop(wid, None)
        self.bankroll += pnl
        self.peak = max(self.peak, self.bankroll)
        self.max_dd = max(self.max_dd, 1.0 - self.bankroll / self.peak)
        self._roll_day(ts)
        if self.bankroll < self.day_start * (1.0 - self.cfg.daily_dd_cap):
            self.halted = True
        c = self.cfg
        if secure_loss:
            # a 'secure' bet lost: the checks do not fit this market; stop for a while
            self.paused_until = int(ts + c.take_profit_pause_s * NS_PER_S)
        if c.take_profit_usd > 0 and not self.secure_only and self.bankroll - self.tp_ref >= c.take_profit_usd:
            if c.after_target == "secure":
                self.secure_only, self.secure_since = True, int(ts)
            else:
                self.paused_until = int(ts + c.take_profit_pause_s * NS_PER_S)
            self.tp_ref = self.bankroll
        return pnl


def backtest(df: pd.DataFrame, p_col: str, cfg: DecisionConfig = DecisionConfig()) -> Dict[str, float]:
    """Sequential paper backtest on OOS rows (one decision per snapshot)."""
    eng = DecisionEngine(cfg)
    d = df.sort_values("ts")
    cur = None
    ys = d.groupby("window_id")["y"].first().to_dict()
    for ts, wid, p, b, a, tau in zip(d["ts"].to_numpy(), d["window_id"].to_numpy(), d[p_col].to_numpy(), d["mkt_bid"].to_numpy(), d["mkt_ask"].to_numpy(), d["tau_s"].to_numpy()):
        if cur is not None and wid != cur:
            eng.settle(cur, int(ys[cur]), int(ts))
        cur = wid
        dec = eng.decide(float(p), float(b), float(a), float(tau), int(wid), int(ts))
        eng.fill(dec, int(wid), int(ts), float(p))
    if cur is not None:
        eng.settle(cur, int(ys[cur]), int(d["ts"].iloc[-1]))
    f = pd.DataFrame(eng.fills)
    n_w = d["window_id"].nunique()
    if f.empty:
        return {"trades": 0, "pnl": 0.0, "return_pct": 0.0, "hit_rate": float("nan"), "avg_edge": float("nan"), "max_dd_pct": 0.0, "sharpe_per_window": float("nan"), "windows": n_w}
    per_w = f.groupby("window_id")["pnl"].sum().reindex(d["window_id"].unique(), fill_value=0.0)
    return {
        "trades": int(len(f)),
        "pnl": float(f["pnl"].sum()),
        "return_pct": float((eng.bankroll / cfg.initial_bankroll - 1) * 100),
        "hit_rate": float((f["pnl"] > 0).mean()),
        "avg_edge": float(f["edge"].mean()),
        "max_dd_pct": float(eng.max_dd * 100),
        "sharpe_per_window": float(per_w.mean() / per_w.std()) if per_w.std() > 0 else float("nan"),
        "windows": int(n_w),
    }


# --------------------------------------------------------------------------
# Research driver
# --------------------------------------------------------------------------

METHODS = ["p_base", "p_base_cal", "p_linear", "p_raw"] + [f"p_cal_{k}" for k in CALIBRATORS if k != "identity"] + ["p_mkt"]


def cross_validate(df: pd.DataFrame, engine_cfg: dict, cv: PurgedWalkForwardCV, mcfg: Optional[ModelConfig] = None, verbose: bool = True) -> pd.DataFrame:
    df = df[usable_mask(df)].sort_values("ts").reset_index(drop=True)
    wid = df["window_id"].to_numpy()
    parts = []
    for k, (tr, te) in enumerate(cv.split(wid)):
        t = time.time()
        m = ProbabilityModel(engine_cfg, mcfg).fit(df[tr])
        pred = m.predict(df[te], all_calibrators=True)
        part = df.loc[te, ["ts", "window_id", "tau_s", "y", "vol_pct", "logm", "rv_3600", "spot_spread_bps"] + [c for c in ("regime",) if c in df]].copy()
        for name, v in pred.items():
            part[name] = v
        part["fold"] = k
        parts.append(part)
        if verbose:
            print(f"  fold {k}: train {int(tr.sum()):>6} rows / test {int(te.sum()):>6} rows "
                  f"({len(np.unique(wid[te]))} windows) best_iter={m.best_iter:<4} "
                  f"LL base={log_loss(pred['p_base'], df.loc[te, 'y'].to_numpy()):.4f} "
                  f"cal={log_loss(pred['p_cal'], df.loc[te, 'y'].to_numpy()):.4f}  [{time.time() - t:.1f}s]", flush=True)
    return pd.concat(parts, ignore_index=True)


def _fmt_table(rows: Dict[str, Dict[str, float]], cols: Sequence[str]) -> str:
    df = pd.DataFrame(rows).T[list(cols)]
    return df.to_string(float_format=lambda x: f"{x:.4f}")


def hawkes_diagnostics(tape, venue_code: int = 1, max_events: int = 4000) -> Dict[str, Dict[str, float]]:
    """Per-regime Hawkes MLE on (aggregated) perp trade arrival times."""
    from .data_pipeline import REGIME_NAMES

    tr = tape.tables["trade"]
    m = tr["venue"] == venue_code
    # unpack each aggregated print into its `count` fills, spread uniformly over
    # the generating second (the generator draws fills per 1 s step)
    rng = np.random.default_rng(0)
    cnt = tr["count"][m]
    base_t = np.repeat(tr["exch_ts"][m] // NS_PER_S, cnt).astype(np.float64)
    ts = np.sort(base_t + rng.random(len(base_t)))
    reg_ts = tape.regime_ts / 1e9
    reg = tape.regime[np.clip(np.searchsorted(reg_ts, ts) - 1, 0, len(reg_ts) - 1)]
    out = {}
    for r, name in enumerate(REGIME_NAMES):
        t = ts[reg == r]
        if len(t) < 200:
            continue
        # contiguous run: take the longest regime episode slice
        gaps = np.diff(t) > 30
        starts = np.r_[0, np.nonzero(gaps)[0] + 1]
        ends = np.r_[starts[1:], len(t)]
        j = int(np.argmax(ends - starts))
        seg = t[starts[j] : ends[j]][:max_events]
        if len(seg) < 100:
            continue
        out[name] = fit_hawkes_exp(seg, seg[-1] - seg[0])
    return out


def run_research(a: argparse.Namespace) -> dict:
    from .data_pipeline import make_synthetic_dataset, replay, build_dataset, load_recorded_events
    from .state_engine import preset_config

    os.makedirs(a.out, exist_ok=True)
    tape = None
    if a.dataset:
        df = pd.read_parquet(a.dataset)
        cfg = preset_config((a.preset if a.preset in ("synthetic_spot", "kalshi_spot") else "synthetic") if "regime" in df else a.preset)
        print(f"loaded dataset {a.dataset}")
    elif a.recorded:
        cfg = preset_config(a.preset)
        print(f"replaying recorded raw data from {a.recorded}")
        snaps, settles = replay(load_recorded_events(a.recorded), cfg, a.cadence, progress=True)
        df = build_dataset(snaps, settles)
    else:
        print(f"== synthetic market: {a.days:g} days, seed {a.seed} ==")
        syn = a.preset if a.preset in ("synthetic_spot", "kalshi_spot") else "synthetic"
        if syn != "synthetic":
            print("   spot venue only (Coinbase / Bitstamp live feeds)"
                  + ("; Kalshi KXBTC15M strike/settlement: 60 s averages" if syn == "kalshi_spot" else ""))
        df, tape, cfg = make_synthetic_dataset(a.days, a.seed, a.cadence, preset=syn)
    engine_cfg = cfg.to_dict()
    if not a.dataset:
        df.to_parquet(os.path.join(a.out, "dataset.parquet"))
    print(f"dataset: {len(df):,} snapshots, usable {int(usable_mask(df).sum()):,}, windows {df['window_id'].nunique()}")

    # thin the grid for training: consecutive 5 s snapshots are near-duplicates
    if a.train_every > 1:
        df = df[((df["ts"] // int(a.cadence * NS_PER_S)) % a.train_every) == 0].copy()

    cv = PurgedWalkForwardCV(n_splits=a.splits, purge_windows=1, embargo_windows=1)
    print(f"== purged walk-forward CV ({a.splits} folds, purge 1 window) ==")
    oof = cross_validate(df, engine_cfg, cv)
    q = synthetic_market_quotes(oof)
    oof = pd.concat([oof, q], axis=1)
    y = oof["y"].to_numpy(np.float64)

    report: dict = {"config": vars(a), "n_oof": int(len(oof)), "oof_windows": int(oof["window_id"].nunique())}
    overall = {m: score_all(oof[m].to_numpy(), y) for m in METHODS if m in oof}
    report["overall"] = overall
    print("\n== out-of-sample scoring (all OOS snapshots) ==")
    print(_fmt_table(overall, ["log_loss", "brier", "reliability", "resolution", "uncertainty", "ece", "auc", "sharpness"]))

    boot = {m: block_bootstrap_delta(oof["p_base"].to_numpy(), oof[m].to_numpy(), y, oof["window_id"].to_numpy()) for m in ("p_base_cal", "p_linear", "p_cal")}
    report["bootstrap_vs_base"] = boot
    print("\n== log-loss change vs analytic prior (window-block bootstrap 95% CI; <0 is better) ==")
    for m, b in boot.items():
        print(f"  {m:<12} {b['delta']:+.4f}  [{b['ci_lo']:+.4f}, {b['ci_hi']:+.4f}]  ({b['windows']} windows)")

    def by(mask_name: str, groups: pd.Series) -> dict:
        res = {}
        for g, idx in oof.groupby(groups).groups.items():
            sub = oof.loc[idx]
            if len(sub) < 200 or sub["y"].nunique() < 2:
                continue
            yy = sub["y"].to_numpy(np.float64)
            res[str(g)] = {f"{m}_{k}": score_all(sub[m].to_numpy(), yy)[k] for m in ("p_base", "p_cal") for k in ("log_loss", "ece")}
            res[str(g)]["n"] = len(sub)
        return res

    vol_reg = np.where(oof["vol_pct"] >= 0.5, "high_vol", "low_vol")
    tau_b = pd.cut(oof["tau_s"], [0, 60, 180, 420, 900], labels=["<1m", "1-3m", "3-7m", "7-15m"])
    report["by_vol_regime"] = by("vol", pd.Series(vol_reg, index=oof.index))
    report["by_tau"] = by("tau", tau_b.astype(str))
    if "regime" in oof:
        from .data_pipeline import REGIME_NAMES

        report["by_true_regime"] = by("regime", oof["regime"].map(lambda r: REGIME_NAMES[int(r)]))
    for key in ("by_vol_regime", "by_tau", "by_true_regime"):
        if key in report:
            print(f"\n== calibration drift {key} ==")
            print(_fmt_table(report[key], ["n", "p_base_log_loss", "p_cal_log_loss", "p_base_ece", "p_cal_ece"]))

    print("\n== reliability (p_cal) ==")
    print(reliability_table(oof["p_cal"].to_numpy(), y).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    report["reliability"] = {m: reliability_table(oof[m].to_numpy(), y).to_dict("records") for m in ("p_base", "p_cal", "p_linear")}

    dcfg = DecisionConfig(edge_threshold=a.edge)
    bt = {m: backtest(oof, m, dcfg) for m in ("p_base", "p_linear", "p_cal")}
    report["backtest"] = bt
    report["decision_config"] = asdict(dcfg)
    print(f"\n== paper EV backtest vs synthetic market quotes (edge >= {a.edge}, taker fee 0.07 p(1-p), slip {dcfg.slippage}) ==")
    print(_fmt_table(bt, ["trades", "pnl", "return_pct", "hit_rate", "avg_edge", "max_dd_pct", "sharpe_per_window"]))
    print("  NOTE: synthetic quotes come from a deliberately naive market maker; this checks the decision\n"
          "  plumbing, it is not evidence of edge on a real venue.")

    if tape is not None:
        hk = hawkes_diagnostics(tape)
        report["hawkes_mle"] = hk
        print("\n== Hawkes MLE on perp aggregated-trade arrivals, longest episode per regime ==")
        for k, v in hk.items():
            print(f"  {k:<9} mu={v['mu']:.3f}/s  branching={v['alpha']:.3f}  beta={v['beta']:.3f}/s  (n={v['n']})")

    print("\n== final model on all data ==")
    final = ProbabilityModel(engine_cfg).fit(df)
    final.save(os.path.join(a.out, "model.pkl"))
    imp = final.feature_importance(20)
    report["final_model"] = final.info
    report["feature_importance"] = imp.to_dict("records")
    print(imp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    oof.to_parquet(os.path.join(a.out, "oof_predictions.parquet"))
    with open(os.path.join(a.out, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nartifacts -> {a.out}/ (model.pkl, report.json, oof_predictions.parquet, dataset.parquet)")
    return report


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Purged walk-forward research run for the BTC 15m digital model")
    ap.add_argument("--days", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cadence", type=float, default=5.0)
    ap.add_argument("--train-every", type=int, default=2, help="keep every k-th snapshot for training")
    ap.add_argument("--splits", type=int, default=5)
    ap.add_argument("--edge", type=float, default=0.03)
    ap.add_argument("--recorded", help="recorder root to replay instead of synthetic data")
    ap.add_argument("--dataset", help="reuse a dataset.parquet from an earlier run")
    ap.add_argument("--preset", default="binance",
                    help="synthetic run: 'synthetic_spot' trains a spot-only model (Coinbase/Bitstamp), "
                         "'kalshi_spot' a spot-only model for Kalshi KXBTC15M (60 s average strike/settlement); "
                         "--recorded: binance | coinbase | bitstamp | path/to/run_info.json")
    ap.add_argument("--out", default="artifacts")
    run_research(ap.parse_args(argv))


if __name__ == "__main__":
    main()


def mirror_decision(eng: "DecisionEngine", d: Decision, p: float, bid: float, ask: float, wid: int,
                    bid_size: float = math.nan, ask_size: float = math.nan) -> Decision:
    """The opposite of bet ``d`` (inverse experiment): when the strategy buys
    YES, buy NO, and the other way round, at the market price of that side,
    staking the same share of this account's bankroll (fees, slippage, whole
    contracts and the book's depth as for any bet). No bet when ``d`` is no
    bet. ``eng`` is the mirror account; its own edge rule is not applied."""
    if d.action == "abstain":
        return Decision("abstain", "mirror:" + d.reason)
    c = eng.cfg
    if eng.entries.get(wid, 0) >= c.max_entries_per_window:
        return Decision("abstain", "window_cap")
    side = "buy_no" if d.action == "buy_yes" else "buy_yes"
    if not (np.isfinite(bid) and np.isfinite(ask)):
        return Decision("abstain", "no_quote")
    px = min((ask if side == "buy_yes" else 1.0 - bid) + c.slippage, 0.999)
    stake = d.frac * eng.bankroll
    k = stake / (px + eng.fee(px))
    avail = ask_size if side == "buy_yes" else bid_size
    if avail == avail:
        k = min(k, avail)
    if c.integer_contracts:
        k = math.floor(k + 1e-9)
    if k < 1 or stake <= 0:
        return Decision("abstain", "stake_below_one_contract")
    cost = px + eng.order_fee(px, k) / k
    q = p if side == "buy_yes" else 1.0 - p  # the strategy's own probability of this side
    edge = q - cost
    return Decision(side, "mirror", edge, cost, k * cost / eng.bankroll, k, k * edge)
