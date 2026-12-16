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

Run offline against the simulated Binance-format exchange::

    python -m btc15m.live_scorer --model artifacts/model.pkl --sim --sim-speed 40 --duration 120

Run against Binance (needs network access to the Binance hosts)::

    python -m btc15m.live_scorer --model artifacts/model.pkl --out live_out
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

from .core import NS_PER_S, PERP, SPOT, fmt_ts, window_end_ns
from .live_feed import (
    BinanceEndpoints,
    BinanceRest,
    BinanceWSProducer,
    Clock,
    FeedStats,
    RawMsg,
    SimClock,
    SimulatedExchange,
    next_seq,
    normalize_raw,
)
from .models_calibration import ProbabilityModel
from .recorder import Recorder
from .state_engine import EngineConfig, MarketState, SnapshotScheduler
from .validation_ev import DecisionConfig, DecisionEngine, diffusion_market_quote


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


class LiveEngine:
    def __init__(self, model: ProbabilityModel, lcfg: LiveConfig, clock: Clock, quotes, dcfg: DecisionConfig,
                 recorder: Optional[Recorder] = None) -> None:
        self.model = model
        self.lcfg = lcfg
        self.clock = clock
        self.quotes = quotes
        self.ecfg = EngineConfig.from_dict(model.engine_cfg)
        self.state = MarketState(self.ecfg)
        self.sched = SnapshotScheduler(lcfg.cadence_s)
        self.decision = DecisionEngine(dcfg)
        self.rec = recorder or Recorder(lcfg.out_dir)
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
        self.live_scores = {"n": 0, "brier_base": 0.0, "brier_cal": 0.0, "ll_base": 0.0, "ll_cal": 0.0}
        self.settled: Deque[dict] = deque(maxlen=50)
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
        dec = self.decision.decide(pv.get("p_cal", math.nan), bid, ask, snap["tau_s"], int(snap["window_id"]), t, safe_mode=bool(reasons))
        self.decision.fill(dec, int(snap["window_id"]), t, pv.get("p_cal", math.nan))
        row = dict(snap)
        row.update({k: v for k, v in pv.items()})
        row.update({
            "mkt_bid": bid, "mkt_ask": ask, "action": dec.action, "reason": dec.reason, "edge": dec.edge,
            "frac": dec.frac, "contracts": dec.contracts, "ev": dec.ev, "bankroll": self.decision.bankroll,
            "safe_mode": bool(reasons), "safe_reasons": ",".join(reasons), "infer_ms": lat_ms,
            "score_lag_ms": score_lag_ms, "nan_frac": nan_frac, "queue_depth": self.q.qsize(), "dropped": self.dropped,
        })
        self.rec.scored(row)
        self.last_row = row
        p_mkt = 0.5 * (bid + ask) if q is not None else math.nan
        self.history.append({
            "ts": t, "window_id": int(snap["window_id"]), "p_base": pv.get("p_base"), "p_cal": pv.get("p_cal"),
            "p_linear": pv.get("p_linear"), "p_mkt": p_mkt, "S": snap["S"], "K": snap["K"],
            "bankroll": self.decision.bankroll, "safe_mode": bool(reasons), "action": dec.action,
        })
        self.n_scored += 1
        if snap.get("is_warmed_up", 0) >= 1 and math.isfinite(pv.get("p_cal", math.nan)):
            self.window_preds.setdefault(int(snap["window_id"]), []).append((pv["p_base"], pv["p_cal"]))
            if len(self.window_preds) > 6:
                self.window_preds.pop(min(self.window_preds))

    def _on_settlement(self, s: dict) -> None:
        wid, y = int(s["window_id"]), int(s["y"])
        preds = self.window_preds.pop(wid, [])
        pnl = self.decision.settle(wid, y, int(s["finalized_ts"]))
        row = dict(s, n_preds=len(preds), pnl=pnl, bankroll=self.decision.bankroll)
        if preds:
            pb = np.clip(np.array([p[0] for p in preds]), 1e-9, 1 - 1e-9)
            pc = np.clip(np.array([p[1] for p in preds]), 1e-9, 1 - 1e-9)
            row["brier_base"] = float(np.mean((pb - y) ** 2))
            row["brier_cal"] = float(np.mean((pc - y) ** 2))
            ls = self.live_scores
            ls["n"] += 1
            ls["brier_base"] += row["brier_base"]
            ls["brier_cal"] += row["brier_cal"]
            ls["ll_base"] += float(-np.mean(y * np.log(pb) + (1 - y) * np.log(1 - pb)))
            ls["ll_cal"] += float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc)))
        self.rec.settlement(row)
        self.settled.append(row)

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
            self.enqueue(RawMsg(self.clock.now_ns(), venue, "depthSnapshot", text, next_seq()))
        except Exception as e:  # noqa: BLE001
            fs = self.feed_stats.get(venue)
            if fs:
                fs.last_error = f"rest depth: {e}"[:200]
        finally:
            self._resync_inflight[venue] = False

    async def oi_loop(self) -> None:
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
        lines = [f"btc15m live (PAPER ONLY)  {fmt_ts(now)} UTC   speed x{self.clock.speed:g}   scored={self.n_scored}"]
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
        lat = np.array(self.lat_ms) if self.lat_ms else np.array([np.nan])
        r = self.last_row or {}
        cur_keys = ("ts", "window_id", "tau_s", "K", "S", "z", "sigma_ann", "p_base", "p_cal", "p_raw", "p_linear",
                    "mkt_bid", "mkt_ask", "action", "reason", "edge", "frac", "contracts", "ev", "bankroll",
                    "safe_mode", "safe_reasons", "infer_ms", "score_lag_ms", "nan_frac", "is_warmed_up",
                    "vol_pct", "perp_vpin", "spot_obi_l1", "perp_svi_300")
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
        if self.web is not None:
            await self.web.start()
        tasks = [asyncio.create_task(self.consume(), name="consumer"),
                 asyncio.create_task(self.rec.run(self.stop), name="recorder"),
                 asyncio.create_task(self.resync_loop(), name="resync"),
                 asyncio.create_task(self.oi_loop(), name="oi"),
                 asyncio.create_task(self.dashboard_loop(), name="dashboard")]
        prod_tasks = [asyncio.create_task(p.run(self.stop) if not isinstance(p, SimulatedExchange) else p.run(self.enqueue, self.stop), name=f"producer{i}") for i, p in enumerate(producers)]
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
            if self.web is not None:
                await self.web.close()


def build_sim(model: ProbabilityModel, a: argparse.Namespace, lcfg: LiveConfig):
    from .data_pipeline import SyntheticConfig, generate_synthetic

    tape = generate_synthetic(SyntheticConfig(days=a.sim_days, seed=a.seed))
    clock = SimClock(int(tape.regime_ts[0]), a.sim_speed)
    eng = LiveEngine(model, lcfg, clock, DiffusionProxyQuotes(), DecisionConfig(edge_threshold=a.edge), Recorder(lcfg.out_dir))
    sim = SimulatedExchange(tape, clock, gap_prob=a.gap_prob)
    eng.feed_stats = sim.stats
    return eng, [sim], sim


def build_binance(model: ProbabilityModel, a: argparse.Namespace, lcfg: LiveConfig):
    clock = Clock()
    ep = BinanceEndpoints(symbol=a.symbol)
    quotes = DiffusionProxyQuotes() if a.proxy_quotes else NoQuotes()
    eng = LiveEngine(model, lcfg, clock, quotes, DecisionConfig(edge_threshold=a.edge), Recorder(lcfg.out_dir))
    producers = []
    for venue, url in ((SPOT, ep.spot_ws), (PERP, ep.perp_ws)):
        st = FeedStats(venue)
        eng.feed_stats[venue] = st
        producers.append(BinanceWSProducer(venue, ep.fmt(url), eng.enqueue, clock, st))
    return eng, producers, BinanceRest(ep)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Live paper-only scorer for P(S_T >= K) on 15m BTC windows")
    ap.add_argument("--model", default="artifacts/model.pkl")
    ap.add_argument("--out", default="live_out")
    ap.add_argument("--duration", type=float, default=None, help="wall-clock seconds to run")
    ap.add_argument("--cadence", type=float, default=1.0)
    ap.add_argument("--edge", type=float, default=0.03)
    ap.add_argument("--no-dashboard", action="store_true", help="disable the terminal dashboard")
    ap.add_argument("--web-port", type=int, default=8765, help="web dashboard port (0 disables)")
    ap.add_argument("--web-host", default="127.0.0.1")
    ap.add_argument("--report", default="artifacts/report.json", help="research report shown in the web dashboard")
    ap.add_argument("--sim", action="store_true", help="simulated Binance-format exchange (offline)")
    ap.add_argument("--sim-speed", type=float, default=30.0)
    ap.add_argument("--sim-days", type=float, default=0.25)
    ap.add_argument("--gap-prob", type=float, default=0.0005, help="sim: probability of dropping a depth diff")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--proxy-quotes", action="store_true", help="live: use the diffusion proxy as p_mkt (demo only)")
    a = ap.parse_args(argv)
    model = ProbabilityModel.load(a.model)
    lcfg = LiveConfig(cadence_s=a.cadence, dashboard=not a.no_dashboard, out_dir=a.out)
    os.makedirs(a.out, exist_ok=True)

    async def _run():
        if a.sim:
            eng, prods, rest = build_sim(model, a, lcfg)
        else:
            vb = model.engine_cfg["venues"][SPOT]["vpin_bucket_volume"]
            print(f"note: model engine config (VPIN bucket {vb}) is used as-is for parity; retrain on recorded Binance data before trusting live probabilities")
            eng, prods, rest = build_binance(model, a, lcfg)
        if a.web_port:
            from .web_dashboard import DashboardServer

            eng.web = DashboardServer(eng.public_state, a.web_host, a.web_port, a.report)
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
