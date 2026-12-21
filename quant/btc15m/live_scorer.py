"""Live streaming inference engine (paper only — no order routing exists).

Topology::

    [WS producer spot] --\\                         /--> Recorder (raw, scored, settlements)
    [WS producer perp] ---+--> asyncio.Queue --> Consumer ---> MarketState.on_event
    [REST resync / OI] --/      (RawMsg text)       |            (O(1) bounded updates)
                                                    +--> SnapshotScheduler.due(recv_ts)
                                                            -> snapshot -> model -> EV/Kelly
                                                            -> health/safe-mode -> log

* Producers never parse JSON and never block (``put_nowait``); the consumer
  does parsing + state updates; heavy work happens only on the snapshot cadence.
* Snapshots are triggered *inside* the consumer by ``SnapshotScheduler`` before
  applying the first message whose arrival time is past the grid point (or by a
  timeout when the queue is idle). The state at a snapshot is therefore exactly
  "all messages with arrival < t" — the same definition replay uses, so
  replaying the recorded raw stream reproduces every live feature exactly
  (tests/test_parity.py checks this).
* Fail-safe: any of {not warmed up, stale feed, book out of sync / resyncing,
  recent data loss, disconnected producer, clock skew, NaN-heavy features,
  inference over latency budget, scoring lag} => ``safe_mode`` => abstain. The
  prediction is still logged for audit.

Real-time BTC-USD from Coinbase's public WebSocket (default; no API key)::

    python -m btc15m.live_scorer --check-live          # 5 s connectivity + price check
    python -m btc15m.live_scorer                        # run (web dashboard on :8765)
    python -m btc15m.live_scorer --feed bitstamp        # or Bitstamp
    python -m btc15m.live_scorer --feed binance         # Binance spot + perp (HTTP 451 in the US)
    python -m btc15m.live_scorer --feed robinhood       # ROBINHOOD_API_KEY / ROBINHOOD_PRIVATE_KEY

Offline against the SIMULATOR (synthetic prices around 60,000, not real BTC)::

    python -m btc15m.live_scorer --sim --sim-speed 40 --duration 120
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional

import numpy as np

from .core import NS_PER_S, PERP, SPOT, fmt_ts, window_end_ns, window_id, window_start_ns
from .live_feed import (
    FEEDS,
    BinanceEndpoints,
    BinanceRest,
    Clock,
    FeedSpec,
    FeedStats,
    RawMsg,
    RobinhoodAuth,
    RobinhoodQuoteProducer,
    SimClock,
    SimulatedExchange,
    StreamBookRest,
    WSProducer,
    bitstamp_subscribe,
    coinbase_subscribe,
    fetch_text,
    next_seq,
    normalize_raw,
)
from .models_calibration import ProbabilityModel
from .recorder import Recorder
from .state_engine import EngineConfig, MarketState, SnapshotScheduler
from .validation_ev import Decision, DecisionConfig, DecisionEngine, diffusion_market_quote


# --------------------------------------------------------------------------
# Market quote sources for the EV filter
# --------------------------------------------------------------------------


class NoQuotes:
    """Default for live: no executable digital quote => always abstain ('no_quote')."""

    name = "none"

    def quote(self, snap: dict, pred: dict):
        return None


class DiffusionProxyQuotes:
    """DEMO/SIM ONLY: a naive diffusion market maker (same as the research
    backtest's synthetic quotes). Replace with a real venue's order book."""

    name = "diffusion_proxy"

    def __init__(self, half_spread: float = 0.01, seed: int = 5) -> None:
        self.hs = half_spread
        self.rng = np.random.default_rng(seed)

    def quote(self, snap: dict, pred: dict):
        lm, rv, tau = snap.get("logm"), snap.get("rv_3600"), snap.get("tau_s")
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (lm, rv, tau)):
            return None
        b, a = diffusion_market_quote(np.array([lm]), np.array([rv]), np.array([tau]), self.rng.standard_normal(1) * 0.05, self.hs)
        return float(b[0]), float(a[0])


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------


@dataclass
class LiveConfig:
    cadence_s: float = 1.0
    latency_budget_ms: float = 50.0
    stale_feed_s: float = 3.0
    max_skew_ms: float = 2000.0
    max_score_lag_ms: float = 1000.0
    data_loss_cooldown_s: float = 30.0
    nan_tolerance: float = 0.35
    queue_max: int = 200_000
    resync_min_interval_s: float = 2.0
    oi_poll_s: float = 10.0
    dashboard: bool = True
    dashboard_every_s: float = 1.0
    out_dir: str = "live_out"
    #: keep the paper account in out_dir/paper_state.json across restarts
    persist_paper: bool = False
    reset_paper: bool = False
    #: keep the saved balances when only the rules changed (logged as a
    #: 'rules_change' record in paper_fills.jsonl)
    upgrade_rules: bool = False
    #: inverse experiment: extra paper accounts that take the opposite side of
    #: every bet of each strategy (model_inv, formula_inv, ta_inv). The normal
    #: accounts and their rules are unchanged; off = no mirror accounts at all
    inverse: bool = False
    # Kalshi only: wait for Kalshi's strike, skip windows where ours is far from
    # it, and correct probabilities for the Coinbase vs index gap (basis.py)
    settlement_basis: bool = True
    # with it: also poll other venues for a composite (composite.py); test hook for HTTP
    composite: bool = True
    composite_fetch: Optional[object] = None


def adapt_engine_config(model_cfg: dict, spec: FeedSpec):
    """Engine config for a live feed: the model's feature definitions, with the
    transport-level settings (which venues exist, how the book is synced) set
    by the feed. Returns (EngineConfig, model_feed_mismatch). A mismatch means
    the model was trained with venues the feed cannot provide (e.g. a Binance
    perp model on Coinbase spot): its LightGBM inputs would be NaN, so the
    engine stays in safe mode and the dashboard leads with the formula."""
    cfg = EngineConfig.from_dict(model_cfg)
    missing = [v for v in cfg.venues if v not in spec.venues]
    if cfg.settlement_venue not in spec.venues:
        raise ValueError(f"feed {spec.name} has no {cfg.settlement_venue} venue")
    for v in missing:
        cfg.venues.pop(v)
    if cfg.lead_venue not in cfg.venues:
        cfg.lead_venue = cfg.settlement_venue
    sv = cfg.venues[SPOT]
    sv.depth_mode, sv.tob_source = spec.depth_mode, spec.tob_source
    return cfg, bool(missing)


def st_inverse_off(eng) -> Optional[dict]:
    """Without --inverse, keep the mirror accounts saved by an earlier run
    untouched in paper_state.json (turning the experiment back on continues them)."""
    return getattr(eng, "_kept_inverse", None)


class LiveEngine:
    def __init__(self, model: ProbabilityModel, lcfg: LiveConfig, clock: Clock, quotes, dcfg: DecisionConfig,
                 recorder: Optional[Recorder] = None, engine_cfg: Optional[EngineConfig] = None,
                 source: Optional[dict] = None, model_feed_mismatch: bool = False, ta=None) -> None:
        self.model = model
        self.lcfg = lcfg
        self.clock = clock
        self.quotes = quotes
        self.ecfg = engine_cfg or EngineConfig.from_dict(model.engine_cfg)
        self.source = source or {"kind": "sim", "feed": "simulator", "label": "SIMULATOR", "symbol": "SYNTH"}
        self.model_feed_mismatch = model_feed_mismatch
        self.state = MarketState(self.ecfg)
        self.sched = SnapshotScheduler(lcfg.cadence_s)
        self.dcfg = dcfg
        from .secure import SecureConfig

        # bets allowed after the take-profit level (dcfg.after_target == 'secure')
        self.secure_cfg = SecureConfig()
        self.secure_last: dict = {}
        self.decision = DecisionEngine(dcfg)
        # shadow strategy: the simple formula (p_base) betting under the same
        # rules against the same quotes — the benchmark the model must beat
        self.shadow = DecisionEngine(dcfg)
        # third strategy: the technical-indicator classifier (ta_strategy.py),
        # same rules but it bets only in its own minute before the close
        self.ta = ta
        self.ta_engine: Optional[DecisionEngine] = None
        if ta is not None:
            import dataclasses

            lo, hi = ta.decision_window()
            self.ta_engine = DecisionEngine(dataclasses.replace(dcfg, tau_min_s=lo, tau_max_s=hi))
        # inverse experiment (--inverse): one mirror account per strategy
        self.inverse: Dict[str, DecisionEngine] = {}
        if lcfg.inverse:
            for k in ("model", "formula") + (("ta",) if ta is not None else ()):
                self.inverse[f"{k}_inv"] = DecisionEngine(dcfg)
        # with Kalshi quotes, paper positions settle on Kalshi's official result
        self.official = getattr(quotes, "name", "") == "kalshi"
        if self.official:
            quotes.on_result = self.on_official_result
            quotes.emit = self.enqueue  # Kalshi's published strike -> recorded event stream
        self.contract_mismatch = self.official and self.ecfg.strike_rule != "avg60"
        # Coinbase vs Kalshi's index (BRTI), measured once per window at the open
        from .basis import BasisTracker

        self.basis: Optional[BasisTracker] = BasisTracker() if self.official and lcfg.settlement_basis else None
        # other BRTI venues (Kraken, Bitstamp, Gemini): a composite closer to Kalshi's index
        self.composite = None
        if self.basis is not None and lcfg.composite:
            from .composite import CompositeIndex

            self.composite = CompositeIndex(clock, None, fetch=lcfg.composite_fetch)
        self.pending_settle: Dict[int, dict] = {}
        self.official_y: Dict[int, tuple] = {}
        self.paper_path = os.path.join(lcfg.out_dir, "paper_state.json")
        self.fills_path = os.path.join(lcfg.out_dir, "paper_fills.jsonl")
        self.model_path = ""
        self.rec = recorder or Recorder(lcfg.out_dir)
        if self.composite is not None:
            self.composite.rec = self.rec
        self.q: asyncio.Queue = asyncio.Queue(maxsize=lcfg.queue_max)
        self.stop = asyncio.Event()
        self.feed_stats: Dict[str, FeedStats] = {}
        self.pending_loss: Dict[str, bool] = {}
        self.dropped = 0
        self.last_loss_ts = 0
        self.lat_ms: Deque[float] = deque(maxlen=600)
        self.over_budget = 0
        self.parse_errors = 0
        self.last_row: Optional[dict] = None
        self.window_preds: Dict[int, List[tuple]] = {}
        self.live_scores = {"n": 0, "brier_base": 0.0, "brier_cal": 0.0, "ll_base": 0.0, "ll_cal": 0.0,
                            "n_mkt": 0, "brier_mkt": 0.0, "brier_cal_m": 0.0, "brier_base_m": 0.0,
                            "n_official": 0, "n_agree": 0, "pnl": 0.0, "pnl_base": 0.0, "fills": 0, "fills_base": 0,
                            "pnl_ta": 0.0, "fills_ta": 0}
        self.settled: Deque[dict] = deque(maxlen=50)
        self.bets: Deque[dict] = deque(maxlen=200)  # recent paper bets (both strategies) for the dashboard
        self.history: Deque[dict] = deque(maxlen=7200)  # compact rows for the web dashboard
        self.n_scored = 0
        self.web = None  # optional web_dashboard.DashboardServer
        self.rest = None
        self._resync_inflight: Dict[str, bool] = {}
        self._resync_last: Dict[str, float] = {}

    # ---- producer sink (hot path) ----------------------------------------
    def enqueue(self, rec: RawMsg) -> None:
        try:
            self.q.put_nowait(rec)
        except asyncio.QueueFull:
            self.dropped += 1
            self.pending_loss[rec.venue] = True

    # ---- consumer ----------------------------------------------------------
    async def consume(self) -> None:
        while not self.stop.is_set():
            timeout = None
            if self.sched.next is not None:
                timeout = max(0.0, (self.sched.next - self.clock.now_ns()) / NS_PER_S / self.clock.speed) + 0.002
            try:
                rec = await asyncio.wait_for(self.q.get(), timeout=timeout if timeout is not None else 0.5)
            except asyncio.TimeoutError:
                rec = None
            if rec is None:
                if self.sched.next is not None and self.q.empty():
                    for t in self.sched.due(self.clock.now_ns()):
                        self._score(t)
                continue
            for t in self.sched.due(rec.recv_ns):
                self._score(t)
            if self.pending_loss:
                for venue in list(self.pending_loss):
                    ctl = RawMsg(rec.recv_ns, venue, "control", '{"kind":"data_loss"}', rec.seq)
                    self.rec.raw(ctl)
                    for ev in normalize_raw(ctl):
                        self.state.on_event(ev)
                    self.last_loss_ts = rec.recv_ns
                self.pending_loss.clear()
            self.rec.raw(rec)
            try:
                evs = normalize_raw(rec)
            except Exception:  # noqa: BLE001 - malformed frame
                self.parse_errors += 1
                continue
            for ev in evs:
                self.state.on_event(ev)

    # ---- scoring ------------------------------------------------------------
    def _ta_decide(self, snap: dict, t: int, wid: int, bid: float, ask: float, bsz: float, asz: float,
                   reasons: List[str], secure=None):
        """The TA strategy's bet for this tick: (Decision, P(YES)) or None."""
        if self.ta is None:
            return None
        lo, hi = self.ta.decision_window()
        tau = snap["tau_s"]
        if not (lo <= tau <= hi):
            return None
        # with Kalshi it waits for the published strike, like the outcome itself
        if self.official and not snap.get("k_official"):
            return None
        r = self.ta.p_yes(wid, snap.get("K", math.nan), t)
        if r is None:
            return None
        p_yes, signal = r
        d = self.ta_engine.decide(p_yes, bid, ask, tau, wid, t, safe_mode=bool(reasons), bid_size=bsz, ask_size=asz,
                                  secure=secure)
        want = "buy_yes" if self.ta.art.direction == "up" else "buy_no"
        if d.action != "abstain" and (not signal or d.action != want):
            # the paper trades only when the classifier says 1 for its direction
            d = Decision("abstain", "no_signal" if not signal else "wrong_direction", d.edge, d.cost)
        self.ta_engine.fill(d, wid, t, p_yes)
        self.ta_last = {"window_id": wid, "p_yes": p_yes, "signal": signal, "action": d.action, "reason": d.reason,
                        "edge": d.edge, "tau_s": tau}
        return d, p_yes

    def _safe_mode_reasons(self, snap: dict, now: int, lat_ms: float, nan_frac: float, score_lag_ms: float) -> List[str]:
        r: List[str] = []
        L = self.lcfg
        if snap.get("is_warmed_up", 0) < 1:
            r.append("warming_up")
        h = self.state.health(now)
        for v in (self.ecfg.settlement_venue, self.ecfg.lead_venue):
            if h.get(f"{v}_age_ms", float("inf")) > L.stale_feed_s * 1000:
                r.append(f"stale_{v}")
            sk = h.get(f"{v}_skew_ms", float("nan"))
            if math.isfinite(sk) and abs(sk) > L.max_skew_ms:
                r.append(f"clock_skew_{v}")
        if self.state.needs_snapshot():
            r.append("book_resync")
        if self.last_loss_ts and now - self.last_loss_ts < L.data_loss_cooldown_s * NS_PER_S:
            r.append("data_loss")
        for k, st in self.feed_stats.items():
            if not st.connected:
                r.append(f"disconnected_{k}")
        if nan_frac > L.nan_tolerance:
            r.append("nan_features")
        if self.model_feed_mismatch:
            r.append("model_feed_mismatch")
        if self.contract_mismatch:
            r.append("contract_mismatch")
        if lat_ms > L.latency_budget_ms:
            r.append("latency_budget")
        if score_lag_ms > L.max_score_lag_ms:
            r.append("score_lag")
        return r

    def _score(self, t: int) -> None:
        st = self.state
        st.on_time(t)
        for s in st.strikes.drain():
            self._on_settlement(s)
        snap = st.snapshot(t)
        t0 = time.perf_counter()
        cols = {k: np.array([v], dtype=np.float64) for k, v in snap.items()}
        try:
            pred = self.model.predict(cols)
            X = self.model.fb.matrix(cols)
            nan_frac = float(np.mean(~np.isfinite(X)))
            pv = {k: float(v[0]) for k, v in pred.items()}
        except Exception as e:  # noqa: BLE001
            pv = {"p_base": math.nan, "p_cal": math.nan, "p_raw": math.nan, "p_linear": math.nan, "error": str(e)[:120]}
            nan_frac = 1.0
        lat_ms = (time.perf_counter() - t0) * 1e3
        self.lat_ms.append(lat_ms)
        score_lag_ms = (self.clock.now_ns() - t) / 1e6 / max(self.clock.speed, 1.0)
        reasons = self._safe_mode_reasons(snap, t, lat_ms, nan_frac, score_lag_ms)
        if not math.isfinite(pv.get("p_cal", math.nan)):
            reasons.append("non_finite_prob")
        q = self.quotes.quote(snap, pv)
        bid, ask = q if q is not None else (math.nan, math.nan)
        bsz, asz = self.quotes.sizes(snap) if q is not None and hasattr(self.quotes, "sizes") else (math.nan, math.nan)
        wid = int(snap["window_id"])
        p_cal, p_base = pv.get("p_cal", math.nan), pv.get("p_base", math.nan)
        bx: dict = {}
        if self.basis is not None:
            # bets wait for Kalshi's strike, and skip windows where ours is far
            # from it (our feed is off); probabilities move onto Kalshi's index
            comp, nv = self.composite.tick(t, snap["S"]) if self.composite is not None else (math.nan, 0)
            if snap.get("k_official"):
                self.basis.observe(wid, self.state.strikes.own_strike(wid), snap["K"])
                if self.composite is not None:
                    self.basis.observe_composite(wid, self.composite.avg(window_start_ns(wid) // NS_PER_S), snap["K"])
                if self.basis.blocked(wid):
                    reasons.append("strike_gap")
            else:
                reasons.append("no_official_strike")
            vt = pv.get("var_total", math.nan)
            mu, sd, src = self.basis.shift(snap["S"], comp, nv)
            p_cal, p_base = self.basis.adjust(p_cal, vt, mu, sd), self.basis.adjust(p_base, vt, mu, sd)
            bx = {"p_cal_adj": p_cal, "p_base_adj": p_base, "kx_basis_bps": self.basis.current(wid),
                  "kx_basis_mu_bps": mu, "kx_basis_sd_bps": sd, "kx_basis_src": src, "kx_comp": comp, "kx_comp_n": nv}
        sec = None
        if any(e is not None and e.secure_only for e in (self.decision, self.shadow, self.ta_engine)):
            # one check of the market for every strategy in secure-only mode (secure.py)
            from .secure import check as secure_check

            sec = secure_check(self.secure_cfg, snap, pv, p_cal, p_base, bid, ask, reasons,
                               bx.get("kx_basis_mu_bps", 0.0), bx.get("kx_basis_sd_bps", 0.0),
                               bx.get("kx_comp", math.nan), int(bx.get("kx_comp_n", 0) or 0))
            self.secure_last = dict(sec.public(), window_id=wid, tau_s=snap["tau_s"])
            bx = dict(bx, secure_reason=sec.reason, secure_z=sec.z, secure_margin_bps=sec.margin_bps, secure_q=sec.q)
        dec = self.decision.decide(p_cal, bid, ask, snap["tau_s"], wid, t, safe_mode=bool(reasons), bid_size=bsz, ask_size=asz,
                                   secure=sec)
        self.decision.fill(dec, wid, t, p_cal)
        # the formula benchmark is not blocked by model-only safe-mode reasons
        sh_reasons = [x for x in reasons if x not in ("model_feed_mismatch", "nan_features", "non_finite_prob")]
        dec_b = self.shadow.decide(p_base, bid, ask, snap["tau_s"], wid, t, safe_mode=bool(sh_reasons), bid_size=bsz, ask_size=asz,
                                   secure=sec)
        self.shadow.fill(dec_b, wid, t, p_base)
        strategies = [("model", dec, p_cal), ("formula", dec_b, p_base)]
        dec_t = self._ta_decide(snap, t, wid, bid, ask, bsz, asz, sh_reasons, sec)
        if dec_t is not None:
            strategies.append(("ta", dec_t[0], dec_t[1]))
        if self.inverse:
            from .validation_ev import mirror_decision

            for strat, d, pp in list(strategies):
                inv = self.inverse.get(f"{strat}_inv")
                if inv is None:
                    continue
                di = mirror_decision(inv, d, pp, bid, ask, wid, bid_size=bsz, ask_size=asz)
                inv.fill(di, wid, t, pp)
                strategies.append((f"{strat}_inv", di, pp))
        for strat, d, pp in strategies:
            if d.action != "abstain":
                self._log_fill({"kind": "fill", "strategy": strat, "ts": t, "window_id": wid, "side": d.action,
                                "secure": d.reason == "secure",
                                "contracts": d.contracts, "cost": d.cost, "edge": d.edge, "p": pp, "mkt_bid": bid,
                                "mkt_ask": ask, "bid_size": bsz, "ask_size": asz, "tau_s": snap["tau_s"], **bx,
                                "ticker": (getattr(self.quotes, "book", None) or {}).get("ticker")})
                key = {"model": "fills", "formula": "fills_base", "ta": "fills_ta"}.get(strat, f"fills_{strat}")
                self.live_scores[key] = self.live_scores.get(key, 0) + 1
                self.save_paper()
        row = dict(snap)
        row.update({k: v for k, v in pv.items()})
        row.update(bx)
        row.update({
            "mkt_bid": bid, "mkt_ask": ask, "action": dec.action, "reason": dec.reason, "edge": dec.edge,
            "frac": dec.frac, "contracts": dec.contracts, "ev": dec.ev, "bankroll": self.decision.bankroll,
            "safe_mode": bool(reasons), "safe_reasons": ",".join(reasons), "infer_ms": lat_ms,
            "score_lag_ms": score_lag_ms, "nan_frac": nan_frac, "queue_depth": self.q.qsize(), "dropped": self.dropped,
            "mkt_bid_size": bsz, "mkt_ask_size": asz, "action_base": dec_b.action, "contracts_base": dec_b.contracts,
            "bankroll_base": self.shadow.bankroll,
        })
        self.rec.scored(row)
        self.last_row = row
        p_mkt = 0.5 * (bid + ask) if q is not None else math.nan
        self.history.append({
            "ts": t, "window_id": int(snap["window_id"]), "p_base": pv.get("p_base"), "p_cal": pv.get("p_cal"),
            "p_linear": pv.get("p_linear"), "p_mkt": p_mkt, "S": snap["S"], "K": snap["K"],
            "bankroll": self.decision.bankroll, "safe_mode": bool(reasons), "action": dec.action,
            "warm": int(snap.get("is_warmed_up", 0) >= 1), "bankroll_base": self.shadow.bankroll,
        })
        self.n_scored += 1
        if snap.get("is_warmed_up", 0) >= 1 and math.isfinite(pv.get("p_cal", math.nan)):
            self.window_preds.setdefault(int(snap["window_id"]), []).append((pv["p_base"], pv["p_cal"], p_mkt))
            if len(self.window_preds) > (40 if self.official else 6):
                self.window_preds.pop(min(self.window_preds))

    def _on_settlement(self, s: dict) -> None:
        """The engine's own (proxy) settlement of a window. With Kalshi quotes
        it waits for the official result; otherwise it settles right away."""
        wid = int(s["window_id"])
        if not self.official:
            return self._finalize(wid, s, int(s["y"]), None)
        self.pending_settle[wid] = s
        if wid in self.official_y:
            y_off, raw = self.official_y.pop(wid)
            self._finalize(wid, s, y_off if y_off >= 0 else int(s["y"]), (y_off, raw))

    def on_official_result(self, wid: int, y_off: int, raw: dict) -> None:
        """Kalshi's result for a window (y_off = -1: none after the give-up time)."""
        s = self.pending_settle.get(wid)
        if s is not None:
            return self._finalize(wid, s, y_off if y_off >= 0 else int(s["y"]), (y_off, raw))
        if wid in self.decision.open or wid in self.shadow.open or any(wid in e.open for e in self.inverse.values()) or y_off < 0:
            # e.g. positions restored after a restart: settle without the proxy record
            s = {"window_id": wid, "K_settle": math.nan, "S_T": math.nan, "y": math.nan, "finalized_ts": self.clock.now_ns()}
            if y_off >= 0:
                return self._finalize(wid, s, y_off, (y_off, raw))
            return
        self.official_y[wid] = (y_off, raw)
        for w in sorted(self.official_y)[:-50]:
            self.official_y.pop(w, None)

    def _finalize(self, wid: int, s: dict, y: int, official: Optional[tuple]) -> None:
        self.pending_settle.pop(wid, None)
        preds = self.window_preds.pop(wid, [])
        ts = int(s.get("finalized_ts") or self.clock.now_ns())
        pnl = self.decision.settle(wid, y, ts)
        pnl_b = self.shadow.settle(wid, y, ts)
        pnl_t = self.ta_engine.settle(wid, y, ts) if self.ta_engine is not None else 0.0
        row = dict(s, n_preds=len(preds), pnl=pnl, bankroll=self.decision.bankroll, pnl_base=pnl_b,
                   bankroll_base=self.shadow.bankroll, y_settled=y)
        ls = self.live_scores
        ls["pnl"] += pnl
        ls["pnl_base"] += pnl_b
        ls["pnl_ta"] = ls.get("pnl_ta", 0.0) + pnl_t
        for name, eng in self.inverse.items():
            v = eng.settle(wid, y, ts)
            ls[f"pnl_{name}"] = ls.get(f"pnl_{name}", 0.0) + v
            row[f"pnl_{name}"], row[f"bankroll_{name}"] = v, eng.bankroll
        if official is not None:
            y_off, raw = official
            row["y_official"] = y_off if y_off >= 0 else None
            row["kalshi_ticker"] = raw.get("ticker")
            fs = raw.get("floor_strike")
            row["kalshi_strike"] = float(fs) if fs not in (None, "") else None
            y_px = s.get("y")
            if y_off >= 0 and y_px == y_px and y_px is not None:
                row["agree"] = int(int(y_px) == y_off)
                ls["n_official"] += 1
                ls["n_agree"] += row["agree"]
        if preds:
            pb = np.clip(np.array([p[0] for p in preds]), 1e-9, 1 - 1e-9)
            pc = np.clip(np.array([p[1] for p in preds]), 1e-9, 1 - 1e-9)
            row["brier_base"] = float(np.mean((pb - y) ** 2))
            row["brier_cal"] = float(np.mean((pc - y) ** 2))
            ls["n"] += 1
            ls["brier_base"] += row["brier_base"]
            ls["brier_cal"] += row["brier_cal"]
            ls["ll_base"] += float(-np.mean(y * np.log(pb) + (1 - y) * np.log(1 - pb)))
            ls["ll_cal"] += float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
            pm = np.array([p[2] for p in preds], dtype=float)
            ok = np.isfinite(pm)
            if ok.any():  # model vs market on the snapshots where the market quoted
                row["brier_mkt"] = float(np.mean((pm[ok] - y) ** 2))
                ls["n_mkt"] += 1
                ls["brier_mkt"] += row["brier_mkt"]
                ls["brier_cal_m"] += float(np.mean((pc[ok] - y) ** 2))
                ls["brier_base_m"] += float(np.mean((pb[ok] - y) ** 2))
        for strat, eng in self._engines():
            for f in eng.fills:
                if f.get("window_id") == wid and not f.get("_logged"):
                    f["_logged"] = True
                    self._log_fill({"kind": "settle", "strategy": strat, "window_id": wid, "side": f["side"], "contracts": f["k"],
                                    "cost": f["cost"], "y": y, "pnl": f["pnl"], "y_official": row.get("y_official")})
        for _, eng in self._engines():
            if len(eng.fills) > 2000:
                del eng.fills[:-1000]
        self.rec.settlement(row)
        self.settled.append(row)
        self.save_paper()

    def _engines(self):
        out = [("model", self.decision), ("formula", self.shadow)]
        if self.ta_engine is not None:
            out.append(("ta", self.ta_engine))
        out.extend(self.inverse.items())
        return out

    def _inverse_config(self) -> dict:
        from dataclasses import asdict

        return {"rule": "opposite side of every bet, same share of the bankroll", "decision": asdict(self.dcfg),
                "accounts": sorted(self.inverse)}

    def _ta_config(self) -> Optional[dict]:
        if self.ta is None:
            return None
        from dataclasses import asdict

        return {"strategy": self.ta.art.describe(), "decision": asdict(self.ta_engine.cfg),
                "model": f"{getattr(self.ta, 'path', '')} sha256:{getattr(self.ta, 'sha', '')}"}

    # ---- paper account persistence -------------------------------------------
    def _track_bet(self, rec: dict) -> None:
        """Keep the recent-bets list (fill -> open, settle -> won / lost / void)."""
        kind = rec.get("kind")
        if kind == "reset":
            self.bets.clear()
        elif kind == "reset_ta":
            for b in [b for b in self.bets if b["strategy"] == "ta"]:
                self.bets.remove(b)
        elif kind == "reset_inverse":
            for b in [b for b in self.bets if str(b["strategy"]).endswith("_inv")]:
                self.bets.remove(b)
        elif kind == "fill":
            k, c = int(rec.get("contracts") or 0), rec.get("cost")
            self.bets.append({"ts": rec.get("ts"), "window_id": rec.get("window_id"), "ticker": rec.get("ticker"),
                              "strategy": rec.get("strategy"), "side": rec.get("side"), "contracts": k, "price": c,
                              "stake": k * c if c is not None else None, "edge": rec.get("edge"), "p": rec.get("p"),
                              "status": "open", "pnl": None, "secure": bool(rec.get("secure"))})
        elif kind == "settle":
            for b in reversed(self.bets):
                if b["strategy"] == rec.get("strategy") and b["window_id"] == rec.get("window_id") and b["status"] == "open":
                    y, pnl = rec.get("y"), rec.get("pnl")
                    b["pnl"] = pnl
                    b["status"] = "void" if y is None or y < 0 else ("won" if (pnl or 0) > 0 else "lost")
                    break

    def _replay_bets(self) -> None:
        """After a restart, rebuild the recent-bets list from paper_fills.jsonl."""
        import json

        if not os.path.exists(self.fills_path):
            return
        try:
            with open(self.fills_path) as f:
                for line in f:
                    try:
                        self._track_bet(json.loads(line))
                    except ValueError:
                        continue
        except OSError:
            pass

    def _log_fill(self, rec: dict) -> None:
        self._track_bet(rec)
        if not self.lcfg.persist_paper:
            return
        try:
            import json

            with open(self.fills_path, "a") as f:
                f.write(json.dumps({k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in rec.items()}) + "\n")
        except OSError:
            pass

    def _paper_config(self) -> dict:
        from dataclasses import asdict

        if self.model_path and not getattr(self, "_model_sha", None):
            import hashlib

            try:
                with open(self.model_path, "rb") as f:
                    self._model_sha = hashlib.sha256(f.read()).hexdigest()[:16]
            except OSError:
                self._model_sha = "?"
        model = f"{self.model_path} sha256:{getattr(self, '_model_sha', '')}" if self.model_path else ""
        sec = {"secure": self.secure_cfg.to_dict()} if self.dcfg.after_target == "secure" else {}
        return {"decision": asdict(self.dcfg), **sec, "model": model, "quotes": getattr(self.quotes, "name", ""),
                "strike_rule": self.ecfg.strike_rule, **({"strike": "kalshi_official"} if self.official else {}),
                **({"settlement_basis": self.basis.config()} if self.basis is not None else {}),
                **({"composite": self.composite.config()} if self.composite is not None else {})}

    def save_paper(self) -> None:
        if not self.lcfg.persist_paper:
            return
        import json

        st = {"config": self._paper_config(), "saved": fmt_ts(self.clock.now_ns()), "model": self.decision.to_state(),
              "formula": self.shadow.to_state(), "live_scores": self.live_scores,
              "basis": self.basis.to_state() if self.basis is not None else None,
              "ta": {"config": self._ta_config(), "state": self.ta_engine.to_state()} if self.ta_engine is not None else None,
              "inverse": ({"config": self._inverse_config(), "state": {k: e.to_state() for k, e in self.inverse.items()}}
                          if self.inverse else st_inverse_off(self))}
        tmp = self.paper_path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(st, f)
            os.replace(tmp, self.paper_path)
        except OSError:
            pass

    def load_paper(self) -> str:
        """Restore the paper account. Refuses to mix runs with different rules."""
        import json

        if not self.lcfg.persist_paper or not os.path.exists(self.paper_path):
            return "new paper account"
        if self.lcfg.reset_paper:
            os.replace(self.paper_path, self.paper_path + f".reset-{int(time.time())}")
            self._log_fill({"kind": "reset", "ts": self.clock.now_ns()})
            return "paper account reset (old state kept as paper_state.json.reset-*)"
        with open(self.paper_path) as f:
            st = json.load(f)
        if st["config"] != self._paper_config() and self.lcfg.upgrade_rules:
            self._log_fill({"kind": "rules_change", "ts": self.clock.now_ns(), "old": st["config"], "new": self._paper_config()})
            upgraded = True
        else:
            upgraded = False
        if st["config"] != self._paper_config() and not upgraded:
            raise SystemExit(
                f"{self.paper_path} was created with different rules or model:\n  saved:   {st['config']}\n  now:     {self._paper_config()}\n"
                "Changing the rules mid-test invalidates it. Use another --out directory for a new test, --reset-paper to start over,\n"
                "or --upgrade-rules to keep the balances under the new rules (logged in paper_fills.jsonl).")
        self.decision.load_state(st["model"])
        self.shadow.load_state(st["formula"])
        self.live_scores.update(st.get("live_scores", {}))
        if self.basis is not None:
            self.basis.load_state(st.get("basis"))
        ta_msg = ""
        if self.ta_engine is not None:
            # the TA account is separate: a new or retrained TA model starts its own
            # account without invalidating the model / formula test
            t = st.get("ta") or {}
            if t.get("config") == self._ta_config() or (upgraded and t.get("state")):
                self.ta_engine.load_state(t["state"])
                ta_msg = f", TA ${self.ta_engine.bankroll:,.2f}"
            else:
                self.live_scores["pnl_ta"], self.live_scores["fills_ta"] = 0.0, 0
                ta_msg = "; TA strategy: new account (new or retrained TA model)"
                self._log_fill({"kind": "reset_ta", "ts": self.clock.now_ns()})
        inv_msg = ""
        if self.inverse:
            # the mirror accounts are separate: new rules or a new strategy set start them over
            iv = st.get("inverse") or {}
            if iv.get("config") == self._inverse_config():
                for k, e in self.inverse.items():
                    e.load_state(iv["state"][k])
                inv_msg = "; inverse experiment: " + ", ".join(f"{k} ${e.bankroll:,.2f}" for k, e in self.inverse.items())
            else:
                for k in self.inverse:
                    self.live_scores[f"pnl_{k}"], self.live_scores[f"fills_{k}"] = 0.0, 0
                self._log_fill({"kind": "reset_inverse", "ts": self.clock.now_ns()})
                inv_msg = "; inverse experiment: new mirror accounts"
        else:
            self._kept_inverse = st.get("inverse")
        self._replay_bets()
        if upgraded:
            self.save_paper()
        up = " (rules upgraded, balances kept)" if upgraded else ""
        return f"paper account restored{up} from {st['saved']} UTC: model ${self.decision.bankroll:,.2f}, formula ${self.shadow.bankroll:,.2f}{ta_msg}{inv_msg}"

    # ---- auxiliary tasks -----------------------------------------------------
    async def resync_loop(self) -> None:
        while not self.stop.is_set():
            for venue in self.state.needs_snapshot():
                now = time.monotonic()
                if self._resync_inflight.get(venue) or now - self._resync_last.get(venue, -1e9) < self.lcfg.resync_min_interval_s / self.clock.speed:
                    continue
                self._resync_inflight[venue] = True
                self._resync_last[venue] = now
                asyncio.create_task(self._fetch_snapshot(venue))
            await asyncio.sleep(0.05)

    async def _fetch_snapshot(self, venue: str) -> None:
        try:
            text = await self.rest.depth(venue)
            if text is not None:  # None: the feed re-subscribes and the snapshot arrives on the socket
                self.enqueue(RawMsg(self.clock.now_ns(), venue, "depthSnapshot", text, next_seq()))
        except Exception as e:  # noqa: BLE001
            fs = self.feed_stats.get(venue)
            if fs:
                fs.last_error = f"rest depth: {e}"[:200]
        finally:
            self._resync_inflight[venue] = False

    async def oi_loop(self) -> None:
        if PERP not in self.ecfg.venues:
            return  # spot-only feed: no open interest
        while not self.stop.is_set():
            try:
                text = await self.rest.open_interest()
                self.enqueue(RawMsg(self.clock.now_ns(), PERP, "openInterest", text, next_seq()))
            except Exception:  # noqa: BLE001
                pass
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=self.lcfg.oi_poll_s / self.clock.speed)
            except asyncio.TimeoutError:
                pass

    async def dashboard_loop(self) -> None:
        while not self.stop.is_set():
            await asyncio.sleep(self.lcfg.dashboard_every_s)
            if self.lcfg.dashboard:
                sys.stdout.write("\x1b[H\x1b[2J" + self.render() + "\n")
                sys.stdout.flush()

    def render(self) -> str:
        r = self.last_row
        now = self.clock.now_ns()
        lines = [f"btc15m (PAPER ONLY)  source: {self.source_label()}  {fmt_ts(now)} UTC   speed x{self.clock.speed:g}   scored={self.n_scored}"]
        if r:
            T = window_end_ns(int(r["window_id"]))
            lines.append(f"window -> {fmt_ts(T)[11:19]}  tau={r['tau_s']:6.1f}s  K={r['K']:.2f}  S={r['S']:.2f}  z={r.get('z', float('nan')):+.3f}  sigma_ann={r.get('sigma_ann', float('nan')):.3f}")
            lines.append(f"P(S_T>=K): base={r.get('p_base', float('nan')):.4f}  cal={r.get('p_cal', float('nan')):.4f}  linear={r.get('p_linear', float('nan')):.4f}   quote={r['mkt_bid']:.3f}/{r['mkt_ask']:.3f} ({self.quotes.name})")
            lines.append(f"decision: {r['action']:<8} reason={r['reason']:<22} edge={r['edge']:+.4f} frac={r['frac']:.4f}  bankroll={r['bankroll']:.2f}")
            lines.append(f"safe_mode={r['safe_mode']}  [{r['safe_reasons']}]")
            lat = np.array(self.lat_ms) if self.lat_ms else np.array([np.nan])
            lines.append(f"infer p50={np.nanpercentile(lat, 50):.2f}ms p99={np.nanpercentile(lat, 99):.2f}ms  lag={r['score_lag_ms']:.0f}ms  queue={self.q.qsize()} dropped={self.dropped} nan_frac={r['nan_frac']:.2f}")
        h = self.state.health(now)
        for v in self.state.venues:
            fs = self.feed_stats.get(v, FeedStats(v))
            bk = str(int(h[f"{v}_book_ok"])) if self.state.venues[v].cfg.depth_mode else "n/a"
            lines.append(
                f"  {v:<4} age={h[f'{v}_age_ms']:8.0f}ms skew={h[f'{v}_skew_ms']:7.1f}ms msgs={int(h[f'{v}_msgs']):>8} "
                f"book_ok={bk} gaps={int(h.get(f'{v}_gaps', 0))} resyncs={int(h.get(f'{v}_resyncs', 0))} "
                f"conn={fs.connected} reconnects={fs.reconnects} err={fs.last_error[:40]}"
            )
        ls = self.live_scores
        if ls["n"]:
            n = ls["n"]
            lines.append(f"live windows={n}  Brier base={ls['brier_base'] / n:.4f} cal={ls['brier_cal'] / n:.4f}  LL base={ls['ll_base'] / n:.4f} cal={ls['ll_cal'] / n:.4f}")
        for s in list(self.settled)[-3:]:
            lines.append(f"  settled {fmt_ts(window_end_ns(int(s['window_id'])))[11:19]} K={s['K_settle']:.2f} S_T={s['S_T']:.2f} y={s['y']} pnl={s['pnl']:+.2f}")
        rw = self.rec.written
        lines.append(f"recorder raw={rw['raw']} scored={rw['scored']} settle={rw['settlement']} dropped={self.rec.dropped}")
        return "\n".join(lines)

    def source_label(self) -> str:
        return ("LIVE: " + self.source["label"]) if self.source.get("kind") == "live" else "SIMULATOR"

    def tick(self) -> dict:
        """Light, frequent update for the web page: the latest market state of
        the settlement venue as of now (every tick, not the 1 s scoring grid)."""
        now = self.clock.now_ns()
        v = self.state.settle
        return {
            "now": now, "msgs": v.n_msgs,
            "age_ms": (now - v.last_msg_ts) / 1e6 if v.last_msg_ts else None,
            "bid": v.bid, "ask": v.ask, "mid": v.mid, "last_trade": v.last_trade_px,
            "last_trade_age_ms": (now - v.last_trade_ts) / 1e6 if getattr(v, "last_trade_ts", 0) else None,
            "skew_ms": v.skew.mean if v.skew.n else None,
        }

    def run_info(self) -> dict:
        return {"source": self.source, "source_label": self.source_label(), "engine_cfg": self.ecfg.to_dict(),
                "model_feed_mismatch": self.model_feed_mismatch, "contract_mismatch": self.contract_mismatch,
                "quotes": getattr(self.quotes, "name", ""), "paper": self._paper_config(),
                "started": fmt_ts(self.clock.now_ns())}

    # ---- orchestration -------------------------------------------------------
    def public_state(self) -> dict:
        """Snapshot for the web dashboard (plain JSON types; NaN cleaned by the server)."""
        now = self.clock.now_ns()
        h = self.state.health(now)
        venues = []
        for v, vs in self.state.venues.items():
            fs = self.feed_stats.get(v, FeedStats(v))
            venues.append({
                "name": v, "age_ms": h.get(f"{v}_age_ms"), "skew_ms": h.get(f"{v}_skew_ms"), "msgs": h.get(f"{v}_msgs"),
                "book_ok": (bool(h[f"{v}_book_ok"]) if vs.cfg.depth_mode else None),
                "gaps": h.get(f"{v}_gaps"), "resyncs": h.get(f"{v}_resyncs"), "connected": fs.connected,
                "reconnects": fs.reconnects, "last_error": fs.last_error,
            })
        lat = np.array(self.lat_ms) if self.lat_ms else np.array([0.0])
        r = self.last_row or {}
        cur_keys = ("ts", "window_id", "tau_s", "K", "k_official", "S", "z", "sigma_ann", "p_base", "p_cal", "p_raw", "p_linear",
                    "mkt_bid", "mkt_ask", "action", "reason", "edge", "frac", "contracts", "ev", "bankroll",
                    "safe_mode", "safe_reasons", "infer_ms", "score_lag_ms", "nan_frac", "is_warmed_up",
                    "vol_pct", "perp_vpin", "spot_obi_l1", "perp_svi_300", "n_rv", "last_trade", "elapsed_s",
                    "mkt_bid_size", "mkt_ask_size", "action_base", "contracts_base", "bankroll_base", "settle_known_frac",
                    "p_cal_adj", "p_base_adj", "kx_basis_bps")
        cur = {k: r.get(k) for k in cur_keys}
        if r:
            cur["window_end"] = window_end_ns(int(r["window_id"]))
            cur["safe_reasons"] = [x for x in str(r.get("safe_reasons", "")).split(",") if x]
        hist = list(self.history)
        if hist:
            cut = hist[-1]["ts"] - 3600 * NS_PER_S
            hist = [x for x in hist if x["ts"] >= cut]
        return {
            "mode": "live", "now": now, "speed": self.clock.speed, "quote_source": self.quotes.name,
            "source": dict(self.source, display=self.source_label()), "model_feed_mismatch": self.model_feed_mismatch,
            "contract_mismatch": self.contract_mismatch, "strike_rule": self.ecfg.strike_rule,
            "kalshi": self.quotes.status(now) if self.official else None,
            "paper": {"model": self.decision.bankroll, "formula": self.shadow.bankroll,
                      "open_model": sum(len(v) for v in self.decision.open.values()),
                      "open_formula": sum(len(v) for v in self.shadow.open.values()),
                      "awaiting_official": len(self.pending_settle), "max_dd_model": self.decision.max_dd,
                      "basis": (dict(self.basis.status(window_id(now)), src=r.get("kx_basis_src"), mu_bps=r.get("kx_basis_mu_bps"),
                                     sd_now_bps=r.get("kx_basis_sd_bps"), comp=r.get("kx_comp"), comp_n=r.get("kx_comp_n"),
                                     **(self.composite.status(now) if self.composite is not None else {}))
                                if self.basis is not None else None),
                      "max_dd_formula": self.shadow.max_dd, "halted": self.decision.halted,
                      "paused_until": {"model": self.decision.paused_until, "formula": self.shadow.paused_until,
                                       **({"ta": self.ta_engine.paused_until} if self.ta_engine is not None else {})},
                      "tp_ref": {"model": self.decision.tp_ref, "formula": self.shadow.tp_ref,
                                 **({"ta": self.ta_engine.tp_ref} if self.ta_engine is not None else {})},
                      "secure_only": {"model": self.decision.secure_only, "formula": self.shadow.secure_only,
                                      **({"ta": self.ta_engine.secure_only} if self.ta_engine is not None else {})},
                      "inverse": ({k: {"bankroll": e.bankroll, "max_dd": e.max_dd, "open": sum(len(v) for v in e.open.values()),
                                       "fills": self.live_scores.get(f"fills_{k}", 0)} for k, e in self.inverse.items()} or None),
                      "secure_last": self.secure_last or None, "secure_rules": self.secure_cfg.to_dict(),
                      "rules": self._paper_config()["decision"], "bets": list(self.bets)[-50:][::-1],
                      "ta": ({"bankroll": self.ta_engine.bankroll, "max_dd": self.ta_engine.max_dd,
                              "open": sum(len(v) for v in self.ta_engine.open.values()), "halted": self.ta_engine.halted,
                              "last": getattr(self, "ta_last", None), **self.ta.status()} if self.ta_engine is not None else None)},
            "warmup_needed": self.ecfg.warmup_min_rv_returns, "tick": self.tick(),
            "initial_bankroll": self.decision.cfg.initial_bankroll, "current": cur, "history": hist,
            "health": {
                "venues": venues, "infer_p50": float(np.nanpercentile(lat, 50)), "infer_p99": float(np.nanpercentile(lat, 99)),
                "queue": self.q.qsize(), "dropped": self.dropped, "parse_errors": self.parse_errors,
                "recorder": dict(self.rec.written, dropped=self.rec.dropped), "scored": self.n_scored,
                "latency_budget_ms": self.lcfg.latency_budget_ms,
            },
            "live_scores": dict(self.live_scores),
            "settled": list(self.settled)[-20:][::-1],
        }

    async def run(self, producers: list, rest, duration_s: Optional[float]) -> None:
        self.rest = rest
        msg = self.load_paper()
        if self.lcfg.persist_paper:
            print(msg, flush=True)
        try:
            import json

            os.makedirs(self.lcfg.out_dir, exist_ok=True)
            with open(os.path.join(self.lcfg.out_dir, "run_info.json"), "w") as f:
                json.dump(self.run_info(), f, indent=1)
        except OSError:
            pass
        if self.web is not None:
            await self.web.start()
        tasks = [asyncio.create_task(self.consume(), name="consumer"),
                 asyncio.create_task(self.rec.run(self.stop), name="recorder"),
                 asyncio.create_task(self.resync_loop(), name="resync"),
                 asyncio.create_task(self.oi_loop(), name="oi"),
                 asyncio.create_task(self.dashboard_loop(), name="dashboard")]
        prod_tasks = [asyncio.create_task(p.run(self.stop) if not isinstance(p, SimulatedExchange) else p.run(self.enqueue, self.stop), name=f"producer{i}") for i, p in enumerate(producers)]
        if self.official:
            prod_tasks.append(asyncio.create_task(self.quotes.run(self.stop), name="kalshi"))
        if self.ta is not None:
            prod_tasks.append(asyncio.create_task(self.ta.run(self.stop), name="ta_candles"))
        if self.composite is not None:
            prod_tasks.append(asyncio.create_task(self.composite.run(self.stop), name="composite"))
        try:
            if duration_s:
                await asyncio.wait_for(self.stop.wait(), timeout=duration_s)
            else:
                await self.stop.wait()
        except asyncio.TimeoutError:
            pass
        finally:
            self.stop.set()
            for t in prod_tasks:
                t.cancel()
            await asyncio.gather(*prod_tasks, return_exceptions=True)
            for t in tasks:
                if t.get_name() != "recorder":
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.save_paper()
            if self.web is not None:
                await self.web.close()


def build_sim(model: ProbabilityModel, a: argparse.Namespace, lcfg: LiveConfig):
    from .data_pipeline import SyntheticConfig, generate_synthetic

    tape = generate_synthetic(SyntheticConfig(days=a.sim_days, seed=a.seed))
    clock = SimClock(int(tape.regime_ts[0]), a.sim_speed)
    eng = LiveEngine(model, lcfg, clock, DiffusionProxyQuotes(), DecisionConfig(edge_threshold=a.edge), Recorder(lcfg.out_dir),
                     source={"kind": "sim", "feed": "simulator", "label": "SIMULATOR", "symbol": "SYNTH",
                             "note": "Synthetic prices: the generator starts near 60,000. This is not the real BTC price."})
    sim = SimulatedExchange(tape, clock, gap_prob=a.gap_prob)
    eng.feed_stats = sim.stats
    return eng, [sim], sim


def make_producers(spec: FeedSpec, sink, clock: Clock, symbol: Optional[str] = None):
    """(producers, feed_stats, rest) for a real exchange feed."""
    stats: Dict[str, FeedStats] = {v: FeedStats(v) for v in spec.venues}
    if spec.name == "coinbase":
        p = WSProducer(SPOT, spec.ws_url, sink, clock, stats[SPOT], stream="cb", subscribe=coinbase_subscribe(symbol or spec.symbol))
        return [p], stats, StreamBookRest({SPOT: p})
    if spec.name == "bitstamp":
        p = WSProducer(SPOT, spec.ws_url, sink, clock, stats[SPOT], stale_s=30.0, stream="bs", subscribe=bitstamp_subscribe(symbol or spec.symbol))
        return [p], stats, StreamBookRest({SPOT: p})
    if spec.name == "binance":
        ep = BinanceEndpoints(symbol=symbol or spec.symbol)
        prods = [WSProducer(v, ep.fmt(url), sink, clock, stats[v]) for v, url in ((SPOT, ep.spot_ws), (PERP, ep.perp_ws))]
        return prods, stats, BinanceRest(ep)
    if spec.name == "robinhood":
        p = RobinhoodQuoteProducer(SPOT, RobinhoodAuth.from_env(), sink, clock, stats[SPOT], symbol=symbol or spec.symbol)
        return [p], stats, StreamBookRest({})
    raise ValueError(spec.name)


def feed_spec(feed: str, ws_url: Optional[str] = None) -> FeedSpec:
    import dataclasses

    spec = FEEDS[feed]
    return dataclasses.replace(spec, ws_url=ws_url, rest_ticker="") if ws_url else spec


def build_live(model: ProbabilityModel, a: argparse.Namespace, lcfg: LiveConfig):
    spec = feed_spec(a.feed, getattr(a, "ws_url", None))
    clock = Clock()
    ecfg, mismatch = adapt_engine_config(model.engine_cfg, spec)
    if a.quotes == "kalshi":
        from .kalshi import DEFAULT_BASES, KalshiConfig, KalshiQuotes

        quotes = KalshiQuotes(clock, None, KalshiConfig(bases=(a.kalshi_base,) if a.kalshi_base else DEFAULT_BASES))
    elif a.quotes == "proxy" or a.proxy_quotes:
        quotes = DiffusionProxyQuotes()
    else:
        quotes = NoQuotes()
    source = {"kind": "live", "feed": spec.name, "label": spec.label, "symbol": a.symbol or spec.symbol, "url": spec.ws_url}
    dcfg = getattr(a, "dcfg", None) or DecisionConfig(edge_threshold=a.edge)
    ta = load_ta(getattr(a, "ta_model", None), clock) if not getattr(a, "no_ta", False) and a.quotes == "kalshi" else None
    eng = LiveEngine(model, lcfg, clock, quotes, dcfg, Recorder(lcfg.out_dir),
                     engine_cfg=ecfg, source=source, model_feed_mismatch=mismatch, ta=ta)
    if a.quotes == "kalshi":
        quotes.rec = eng.rec  # record every Kalshi response raw
    if ta is not None:
        ta.rec = eng.rec  # and every Coinbase candle response the TA strategy used
    producers, stats, rest = make_producers(spec, eng.enqueue, clock, a.symbol)
    eng.feed_stats = stats
    return eng, producers, rest


def load_ta(path: Optional[str], clock):
    """The technical-indicator strategy (ta_strategy.py), if its artifact exists."""
    path = path or "artifacts_ta/ta_model.pkl"
    if not os.path.exists(path):
        return None
    import hashlib

    from .ta_strategy import TAStrategy, load_artifact

    ta = TAStrategy(load_artifact(path), clock)
    ta.path = path
    with open(path, "rb") as f:
        ta.sha = hashlib.sha256(f.read()).hexdigest()[:16]
    print(f"TA strategy (paper, from {path}): {ta.art.describe()}", flush=True)
    return ta


#: backwards-compatible name
def build_binance(model: ProbabilityModel, a: argparse.Namespace, lcfg: LiveConfig):
    a.feed = "binance"
    return build_live(model, a, lcfg)


# --------------------------------------------------------------------------
# --check-live: is the real feed reachable, and what does it say right now?
# --------------------------------------------------------------------------


async def check_live(feed: str, seconds: float = 5.0, symbol: Optional[str] = None, ws_url: Optional[str] = None) -> int:
    """Connect to the real exchange for ``seconds``, then print the live price,
    message latency and the source. Exit code 0 only if real prices arrived."""
    from .state_engine import MarketState, preset_config

    spec = feed_spec(feed, ws_url)
    clock = Clock()
    msgs: List[RawMsg] = []
    producers, stats, _ = make_producers(spec, msgs.append, clock, symbol)
    print(f"connecting to {spec.label} at {spec.ws_url} for {seconds:g}s  (not the simulator) ...", flush=True)
    stop = asyncio.Event()
    t0 = time.monotonic()
    tasks = [asyncio.create_task(p.run(stop)) for p in producers]
    first_ms = None
    while time.monotonic() - t0 < seconds:
        await asyncio.sleep(0.05)
        if first_ms is None and msgs:
            first_ms = (time.monotonic() - t0) * 1e3
    stop.set()
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    cfg, _ = adapt_engine_config(preset_config("coinbase" if spec.venues == (SPOT,) else "binance").to_dict(), spec)
    st = MarketState(cfg)
    lat, n_trades, last_trade_exch = [], 0, 0
    for m in msgs:
        if m.stream == "control":
            continue  # the 'disconnect' we cause by closing the test socket
        try:
            evs = normalize_raw(m)
        except Exception:  # noqa: BLE001
            continue
        for ev in evs:
            if getattr(ev, "venue", SPOT) not in st.venues:
                continue
            st.on_event(ev)
            if ev.venue == SPOT and getattr(ev, "exch_ts", 0) > 0 and type(ev).__name__ in ("Trade", "BookDelta", "BBO", "BookSnapshot"):
                lat.append((ev.ts - ev.exch_ts) / 1e6)
            if type(ev).__name__ == "Trade" and ev.venue == SPOT:
                n_trades += 1
                last_trade_exch = ev.exch_ts
    v = st.venues[SPOT]
    for k, fs in stats.items():
        print(f"  {k:<4} connected_once={fs.connects > 0} msgs={fs.msgs} errors={fs.errors} {('last_error=' + fs.last_error) if fs.last_error else ''}")
    ok = v.mid > 0 or v.last_trade_px == v.last_trade_px
    if not ok:
        print("FAILED: no prices received. Check your internet connection / firewall, or try another --feed.")
        return 1
    print(f"source        : LIVE {spec.label}  ({spec.ws_url})  -- simulator: NO")
    if v.last_trade_px == v.last_trade_px:
        print(f"last trade    : ${v.last_trade_px:,.2f}  at {fmt_ts(last_trade_exch)} UTC  ({n_trades} trades in {seconds:g}s)")
    if v.mid > 0:
        print(f"best bid/ask  : ${v.bid:,.2f} / ${v.ask:,.2f}   mid ${v.mid:,.2f}   spread {(v.ask - v.bid) / v.mid * 1e4:.2f} bps")
    if first_ms is not None:
        print(f"first message : {first_ms:.0f} ms after connecting")
    if lat:
        a = np.array(lat)
        print(f"latency       : exchange timestamp -> received here: median {np.median(a):.0f} ms, p90 {np.percentile(a, 90):.0f} ms "
              f"({len(a)} msgs; includes any offset between your clock and the exchange's)")
    if spec.rest_ticker:
        try:
            import json

            j = json.loads(await fetch_text(spec.rest_ticker, timeout=5.0))
            px = float(j.get("price") or j.get("last"))
            print(f"REST check    : {spec.rest_ticker} says ${px:,.2f}")
        except Exception as e:  # noqa: BLE001
            print(f"REST check    : skipped ({type(e).__name__})")
    return 0


def default_model_path(feed: str, sim: bool, quotes: str = "none") -> str:
    """Kalshi quotes want the avg60 (Kalshi contract) model; spot-only feeds a
    spot-only model; otherwise the default research model."""
    if not sim and quotes == "kalshi" and os.path.exists("artifacts_kalshi/model.pkl"):
        return "artifacts_kalshi/model.pkl"
    if not sim and FEEDS[feed].venues == (SPOT,) and os.path.exists("artifacts_spot/model.pkl"):
        return "artifacts_spot/model.pkl"
    return "artifacts/model.pkl"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Live paper-only scorer for P(S_T >= K) on 15m BTC windows")
    ap.add_argument("--model", default=None, help="default: artifacts_spot/model.pkl for spot-only feeds if present, else artifacts/model.pkl")
    ap.add_argument("--feed", default="coinbase", choices=sorted(FEEDS), help="real-time source (default: coinbase, public, no key)")
    ap.add_argument("--check-live", action="store_true", help="connect to the real feed for a few seconds, print the live price and latency, exit")
    ap.add_argument("--check-seconds", type=float, default=5.0)
    ap.add_argument("--check-kalshi", action="store_true", help="read the live Kalshi KXBTC15M market and its order book, exit")
    ap.add_argument("--quotes", default="kalshi", choices=["kalshi", "none", "proxy"],
                    help="market prices for paper bets: kalshi (KXBTC15M, read-only, default), none, proxy (demo only)")
    ap.add_argument("--kalshi-base", default=None, help="override the Kalshi API base URL (testing)")
    ap.add_argument("--reset-paper", action="store_true", help="start a new paper account in --out (keeps the old file)")
    ap.add_argument("--inverse", action="store_true",
                    help="experiment: extra paper accounts that bet the opposite side of every bet (normal accounts unchanged)")
    ap.add_argument("--upgrade-rules", action="store_true", help="keep the saved paper balances when the rules changed (logged as rules_change)")
    ap.add_argument("--ta-model", default=None, help="TA strategy artifact (default artifacts_ta/ta_model.pkl if it exists)")
    ap.add_argument("--no-ta", action="store_true", help="do not run the TA strategy")
    ap.add_argument("--no-basis", action="store_true", help="Kalshi: no strike-gap filter and no Coinbase vs index correction")
    ap.add_argument("--no-composite", action="store_true", help="Kalshi: do not poll Kraken / Bitstamp / Gemini for the composite")
    ap.add_argument("--ws-url", default=None, help="override the WebSocket URL of --feed coinbase|bitstamp (testing against a local server)")
    ap.add_argument("--out", default="live_out")
    ap.add_argument("--duration", type=float, default=None, help="wall-clock seconds to run")
    ap.add_argument("--cadence", type=float, default=1.0)
    ap.add_argument("--edge", type=float, default=0.03, help="min edge after fees (the pre-registered Kalshi test uses 0.03)")
    ap.add_argument("--no-dashboard", action="store_true", help="disable the terminal dashboard")
    ap.add_argument("--web-port", type=int, default=8765, help="web dashboard port (0 disables)")
    ap.add_argument("--web-host", default="127.0.0.1")
    ap.add_argument("--report", default="artifacts/report.json", help="research report shown in the web dashboard")
    ap.add_argument("--sim", action="store_true", help="SIMULATOR: synthetic prices (around 60,000), offline; not real BTC")
    ap.add_argument("--sim-speed", type=float, default=30.0)
    ap.add_argument("--sim-days", type=float, default=0.25)
    ap.add_argument("--gap-prob", type=float, default=0.0005, help="sim: probability of dropping a depth diff")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--symbol", default=None, help="override the feed's symbol (BTC-USD / btcusd / BTCUSDT)")
    ap.add_argument("--proxy-quotes", action="store_true", help="live: use the diffusion proxy as p_mkt (demo only)")
    a = ap.parse_args(argv)
    if a.check_live:
        sys.exit(asyncio.run(check_live(a.feed, a.check_seconds, a.symbol, a.ws_url)))
    if a.check_kalshi:
        from .kalshi import DEFAULT_BASES, check_kalshi

        sys.exit(asyncio.run(check_kalshi((a.kalshi_base,) if a.kalshi_base else DEFAULT_BASES)))
    a.model = a.model or default_model_path(a.feed, a.sim, a.quotes)
    model = ProbabilityModel.load(a.model)
    kalshi_live = not a.sim and a.quotes == "kalshi"
    lcfg = LiveConfig(cadence_s=a.cadence, dashboard=not a.no_dashboard, out_dir=a.out,
                      persist_paper=kalshi_live, reset_paper=a.reset_paper, upgrade_rules=a.upgrade_rules, inverse=a.inverse,
                      settlement_basis=not a.no_basis, composite=not a.no_composite)
    os.makedirs(a.out, exist_ok=True)

    async def _run():
        if a.sim:
            print("SIMULATOR: synthetic prices (start near 60,000), not the real BTC price. Drop --sim for live data.")
            eng, prods, rest = build_sim(model, a, lcfg)
        else:
            if kalshi_live:
                from .validation_ev import kalshi_paper_config

                a.dcfg = kalshi_paper_config(edge_threshold=a.edge)
            eng, prods, rest = build_live(model, a, lcfg)
            eng.model_path = a.model
            if eng.contract_mismatch:
                print("note: this model was not trained for the Kalshi contract (60 s average strike / settlement);\n"
                      "      it stays in SAFE MODE. Train one (about 5 min), then restart:\n"
                      "        python -m btc15m.validation_ev --preset kalshi_spot --out artifacts_kalshi")
            if kalshi_live:
                print(f"paper bets vs Kalshi KXBTC15M (read-only, no orders, fake money). Rules: {eng.dcfg}")
            print(f"source: {eng.source_label()} ({a.ws_url or FEEDS[a.feed].ws_url})  model: {a.model}")
            if eng.model_feed_mismatch:
                print("note: this model was trained with a Binance perp venue that this feed does not have. Its LightGBM\n"
                      "      inputs would be missing, so the bot shows the formula probability and stays in SAFE MODE.\n"
                      "      Train a spot-only model once (about 5 min), then restart:\n"
                      "        python -m btc15m.validation_ev --preset synthetic_spot --out artifacts_spot")
            print("note: the model was trained on synthetic data; treat live probabilities as research output, paper only.")
        if a.web_port:
            from .web_dashboard import DashboardServer

            eng.web = DashboardServer(eng.public_state, a.web_host, a.web_port, a.report, tick_provider=eng.tick)
        await eng.run(prods, rest, a.duration)
        if not lcfg.dashboard:
            print(eng.render())
        print(f"\nlogs -> {a.out}/ (raw/, scored/, settlements.jsonl)")

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
