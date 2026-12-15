"""One forward-validation step: sync candles, record decisions, simulate paper execution.

``process`` is the whole step with the network replaced by two small interfaces
(``MarketSource``, ``BookObserver``) so it can be tested without a connection. It is
idempotent: running it twice in a row appends no duplicate candles, decisions or fills.

Two ledgers are kept (protocol section 4):

* the SIGNAL ledger - decisions of the frozen rule on closed 4h bars; its trades are
  rebuilt from the stored candles with the Phase 5 cost model; it does not depend on
  this process being online;
* the PAPER ledger - what a paper account would actually have done: it trades only
  when a run happens within ``max_execution_delay_minutes`` of a decision, prices fills
  from the observed order book, and passes the liquidity, risk and safety gates.

No order is ever sent anywhere. There is no code path to an exchange order endpoint.
"""

from __future__ import annotations

import itertools
import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import pandas as pd

from cryptoquant.config import AppConfig
from cryptoquant.core.errors import TradingHaltedError
from cryptoquant.core.timeutils import Timeframe, last_closed_open_time
from cryptoquant.core.types import Candle
from cryptoquant.forward.frozen import H4, M15, ema_state, fingerprint, initial_equity
from cryptoquant.forward.ledger import Ledger, candle_values, ledger_frame, row_values
from cryptoquant.risk.gate import PaperRiskGate, RiskState
from cryptoquant.safety import ExecutionMode, OrderGuard, evaluate_safety

log = logging.getLogger(__name__)

REVISION_LOOKBACK_BARS = 6


# --------------------------------------------------------------------------- interfaces
class MarketSource(Protocol):
    def closed_candles(self, tf: Timeframe, start_ms: int, end_ms: int) -> list[Candle]: ...

    def rejected_rows(self) -> list[dict[str, Any]]: ...

    def clock(self) -> dict[str, Any] | None: ...


@dataclass
class Observation:
    """What a short live order-book session saw. ``verdict`` is the liquidity gate's
    answer for the paper order size (``LiquidityVerdict.as_dict()`` shape)."""

    verdict: dict[str, Any] | None
    stream: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


class BookObserver(Protocol):
    def observe(self, quote_notional: float) -> Observation: ...


# --------------------------------------------------------------------------- state
@dataclass
class PaperState:
    cash: float
    qty: float
    entry_cost: float  # quote paid for the open position, fee included
    entry_fill_id: int
    last_fill_id: int
    risk: RiskState

    @classmethod
    def initial(cls, equity: float, now_ms: int) -> PaperState:
        return cls(equity, 0.0, 0.0, 0, 0, RiskState.initial(equity, now_ms))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["risk"] = self.risk.to_dict()
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PaperState:
        d = dict(d)
        d["risk"] = RiskState.from_dict(d["risk"])
        return cls(**d)

    @property
    def long(self) -> bool:
        return self.qty > 0

    def equity(self, price: float) -> float:
        return self.cash + self.qty * price


def apply_fill(state: PaperState, fill: dict[str, Any]) -> float | None:
    """Apply a filled paper order. Returns the realised PnL for an exit."""
    if fill["kind"] == "entry":
        state.cash -= fill["quote_total"]
        state.qty = fill["qty"]
        state.entry_cost = fill["quote_total"]
        state.entry_fill_id = fill["fill_id"]
        state.last_fill_id = fill["fill_id"]
        return None
    pnl = float(fill["quote_total"] - state.entry_cost)
    state.cash += fill["quote_total"]
    state.qty = 0.0
    state.entry_cost = 0.0
    state.last_fill_id = fill["fill_id"]
    return pnl


# --------------------------------------------------------------------------- result
@dataclass
class StepResult:
    status: str
    run: dict[str, Any]

    @property
    def exit_code(self) -> int:
        return {"ok": 0, "refused_fingerprint": 3, "no_freeze": 3}.get(self.status, 0)


# --------------------------------------------------------------------------- step
class ForwardStep:
    def __init__(
        self,
        cfg: AppConfig,
        ledger: Ledger,
        source: MarketSource,
        observer: BookObserver,
        *,
        guard: OrderGuard | None = None,
    ) -> None:
        self.cfg = cfg
        self.ledger = ledger
        self.source = source
        self.observer = observer
        self.guard = guard or OrderGuard(cfg)
        self.gate = PaperRiskGate(cfg.risk)
        self.events: list[dict[str, Any]] = []

    # ----------------------------------------------------------------- entry
    def process(self, now_ms: int) -> StepResult:
        freeze = self.ledger.read_json("freeze.json")
        run: dict[str, Any] = {"run_at_ms": now_ms, "provenance": "forward"}
        if freeze is None:
            run["status"] = "no_freeze"
            return StepResult("no_freeze", run)
        fp = fingerprint(self.cfg)
        run["fingerprint"] = fp["fingerprint"]
        if fp["fingerprint"] != freeze["fingerprint"]:
            run["status"] = "refused_fingerprint"
            run["expected_fingerprint"] = freeze["fingerprint"]
            self.ledger.append("runs.jsonl", [run])
            return StepResult("refused_fingerprint", run)

        safety = evaluate_safety(self.cfg)
        run["safety_mode"] = safety.mode.value
        run["safety_reasons"] = list(safety.reasons)
        fstart = int(freeze["forward_start_ms"])
        run["data"] = {
            "h4": self._sync(H4, int(freeze["warmup_start_ms"]), fstart, now_ms),
            "m15": self._sync(M15, fstart, fstart, now_ms),
            "rest_rejected_rows": len(self.source.rejected_rows()),
            "clock": self.source.clock(),
        }
        run["decisions_appended"] = self._decide(fstart, now_ms)
        paper_ok = safety.trading_allowed and safety.mode is ExecutionMode.PAPER
        run["paper"] = self._paper(now_ms, paper_allowed=paper_ok)
        run["status"] = "ok"
        self.ledger.append("events.jsonl", self.events)
        run["events"] = len(self.events)
        self.ledger.append("runs.jsonl", [run])
        return StepResult("ok", run)

    # ----------------------------------------------------------------- candles
    def _sync(self, tf: Timeframe, start_ms: int, fstart: int, now_ms: int) -> dict[str, Any]:
        stored = self.ledger.read_candles(tf)
        last_closed = last_closed_open_time(
            now_ms, tf, int(self.cfg.data.candle_close_grace_seconds * 1000)
        )
        fetch_from = start_ms
        if stored:
            fetch_from = max(start_ms, stored[-1]["open_time_ms"] - REVISION_LOOKBACK_BARS * tf.ms)
        fetched = (
            self.source.closed_candles(tf, fetch_from, last_closed)
            if fetch_from <= last_closed
            else []
        )
        by_time = {r["open_time_ms"]: r for r in stored}
        revisions = 0
        for c in fetched:
            old = by_time.get(c.open_time_ms)
            if old is not None and row_values(old) != candle_values(c):
                revisions += 1
                self.events.append(
                    {
                        "at_ms": now_ms,
                        "type": "candle_revision",
                        "timeframe": tf.value,
                        "open_time_ms": c.open_time_ms,
                        "stored": list(row_values(old)),
                        "exchange": list(candle_values(c)),
                    }
                )
        last_stored = stored[-1]["open_time_ms"] if stored else -1
        new = [c for c in fetched if c.open_time_ms > last_stored]
        warm = [c for c in new if c.open_time_ms < fstart]
        fwd = [c for c in new if c.open_time_ms >= fstart]
        self.ledger.append_candles(tf, warm, "warmup")
        self.ledger.append_candles(tf, fwd, "forward")
        times = [last_stored] if stored else []
        times += [c.open_time_ms for c in new]
        gaps = [(a, b) for a, b in itertools.pairwise(times) if b - a != tf.ms]
        for a, b in gaps:
            self.events.append(
                {
                    "at_ms": now_ms,
                    "type": "candle_gap",
                    "timeframe": tf.value,
                    "after_open_ms": a,
                    "next_open_ms": b,
                    "missing_bars": (b - a) // tf.ms - 1,
                }
            )
        latest = new[-1].open_time_ms if new else last_stored
        # Nothing is expected before the series starts (15m before the forward start).
        stale = last_closed >= start_ms and latest < last_closed
        if stale:
            self.events.append(
                {
                    "at_ms": now_ms,
                    "type": "stale_data",
                    "timeframe": tf.value,
                    "latest_open_ms": latest,
                    "expected_open_ms": last_closed,
                }
            )
        return {
            "appended": len(new),
            "revisions": revisions,
            "gaps": len(gaps),
            "latest_open_ms": latest,
            "expected_open_ms": last_closed,
            "stale": stale,
        }

    def _frame(self, tf: Timeframe) -> pd.DataFrame:
        return ledger_frame(self.ledger, tf)

    # ----------------------------------------------------------------- decisions
    def _decide(self, fstart: int, now_ms: int) -> int:
        h4 = self._frame(H4)
        if h4.empty:
            return 0
        st = ema_state(h4, self.cfg.indicators)
        fwd = st[st["open_time_ms"] >= fstart]
        done = {d["bar_open_ms"] for d in self.ledger.read_jsonl("decisions.jsonl")}
        rows: list[dict[str, Any]] = []
        prev = False  # protocol: flat before the first forward decision
        for r in fwd.to_dict("records"):
            cur = bool(r["state"])
            if int(r["open_time_ms"]) not in done:
                action = {
                    (False, True): "enter",
                    (True, True): "hold_long",
                    (True, False): "exit",
                    (False, False): "no_trade",
                }[(prev, cur)]
                rows.append(
                    {
                        "bar_open_ms": int(r["open_time_ms"]),
                        "decision_at_ms": int(r["close_time_ms"]),
                        "recorded_at_ms": now_ms,
                        "record_delay_ms": now_ms - int(r["close_time_ms"]),
                        "close": float(r["close"]),
                        "ema_fast": float(r["ema_fast"]),
                        "ema_slow": float(r["ema_slow"]),
                        "state_long": cur,
                        "action": action,
                        "provenance": "forward",
                    }
                )
            prev = cur
        return self.ledger.append("decisions.jsonl", rows)

    # ----------------------------------------------------------------- paper
    def _load_state(self, now_ms: int) -> PaperState:
        raw = self.ledger.read_json("paper_state.json")
        state = (
            PaperState.from_dict(raw)
            if raw
            else PaperState.initial(initial_equity(self.cfg), now_ms)
        )
        # Crash recovery: a fill appended but not yet applied to the saved state.
        for f in self.ledger.read_jsonl("fills.jsonl"):
            if f["status"] == "filled" and f["fill_id"] > state.last_fill_id:
                pnl = apply_fill(state, f)
                if pnl is not None:
                    self.gate.record_exit(state.risk, pnl, f["executed_at_ms"])
                self.events.append(
                    {"at_ms": now_ms, "type": "state_recovered", "fill_id": f["fill_id"]}
                )
        return state

    def _mark_price(self) -> float | None:
        rows = self.ledger.read_candles(M15)
        return float(rows[-1]["close"]) if rows else None

    def _paper(self, now_ms: int, *, paper_allowed: bool) -> dict[str, Any]:
        state = self._load_state(now_ms)
        decisions = self.ledger.read_jsonl("decisions.jsonl")
        latest = decisions[-1] if decisions else None
        price = self._mark_price()
        out: dict[str, Any] = {"position_before": "long" if state.long else "flat"}
        if price is not None:
            for ev in self.gate.mark(state.risk, state.equity(price), now_ms):
                self.events.append({"at_ms": now_ms, "type": ev, "detail": state.risk.halt_reason})
        # A halt flattens an open position. While halted, entry signals are still
        # attempted so that the risk gate's veto is recorded for every one of them.
        forced = state.risk.halted and state.long
        target_long = bool(latest and latest["state_long"]) and not forced
        notional = (
            state.qty * price
            if state.long and price is not None
            else self.gate.max_notional(state.cash, self.cfg.costs.taker_fee_bps / 1e4)
        )
        obs = self.observer.observe(notional)
        out["observation"] = {
            "stream": obs.stream,
            "error": obs.error,
            "liquidity_ok": bool(obs.verdict and obs.verdict["ok"]),
            "liquidity_reasons": (obs.verdict or {}).get("reasons", []),
            "quote_notional": notional,
        }
        if target_long != state.long and latest is not None:
            fill = self._order(
                state,
                latest,
                obs,
                now_ms,
                paper_allowed=paper_allowed,
                forced=forced,
                notional=notional,
            )
            self.ledger.append("fills.jsonl", [fill])
            out["order"] = {k: fill[k] for k in ("fill_id", "kind", "status", "reasons")}
            if fill["status"] == "filled":
                pnl = apply_fill(state, fill)
                if pnl is not None:
                    self.gate.record_exit(state.risk, pnl, now_ms)
                if price is not None:
                    self.gate.mark(state.risk, state.equity(price), now_ms)
        out["position_after"] = "long" if state.long else "flat"
        out["equity_mark"] = state.equity(price) if price is not None else None
        out["mark_price"] = price
        out["risk"] = state.risk.to_dict()
        self.ledger.write_json_atomic("paper_state.json", state.to_dict())
        return out

    def _order(
        self,
        state: PaperState,
        decision: dict[str, Any],
        obs: Observation,
        now_ms: int,
        *,
        paper_allowed: bool,
        forced: bool,
        notional: float,
    ) -> dict[str, Any]:
        kind = "exit" if state.long else "entry"
        fills = self.ledger.read_jsonl("fills.jsonl")
        fid = max((f["fill_id"] for f in fills), default=0) + 1
        delay = now_ms - int(decision["decision_at_ms"])
        row: dict[str, Any] = {
            "fill_id": fid,
            "kind": kind,
            "decision_bar_open_ms": decision["bar_open_ms"],
            "decision_at_ms": decision["decision_at_ms"],
            "executed_at_ms": now_ms,
            "delay_ms": delay,
            "forced_by": "drawdown_halt" if forced else None,
            "provenance": "forward",
            "simulated": True,
        }
        reasons: list[str] = []
        if not paper_allowed:
            reasons.append("safety_not_paper")
        if not forced and delay > self.cfg.forward.max_execution_delay_minutes * 60_000:
            reasons.append("no_run_within_delay")
        if kind == "entry":
            reasons += self.gate.entry_vetoes(state.risk, state.cash, now_ms)
        v = obs.verdict
        if v is None or not v["ok"]:
            reasons.append("liquidity_veto" if v else f"no_observation:{obs.error}")
            if v:
                row["liquidity_reasons"] = v["reasons"]
        est = (v or {}).get("entry" if kind == "entry" else "exit")
        if not reasons and (est is None or est.get("avg_price") is None):
            reasons.append("no_book_estimate")
        if not reasons:
            try:
                self.guard.check_paper_order()
            except TradingHaltedError as exc:
                reasons.append(f"order_guard:{exc}")
        if reasons:
            row.update(status="rejected", reasons=reasons)
            return row
        assert est is not None
        return self._price(row, kind, est, state, notional)

    def _price(
        self,
        row: dict[str, Any],
        kind: str,
        est: dict[str, Any],
        state: PaperState,
        notional: float,
    ) -> dict[str, Any]:
        c = self.cfg.costs
        lat = c.latency_slippage_bps / 1e4
        fee = c.taker_fee_bps / 1e4
        book = float(est["avg_price"])
        step = self.cfg.backtest.qty_step
        if kind == "entry":
            px = book * (1 + lat)
            qty = int(notional / px / step + 1e-9) * step
            gross = qty * px
            if gross < self.cfg.backtest.min_notional_quote:
                row.update(status="rejected", reasons=["below_min_notional"])
                return row
            total = gross * (1 + fee)
        else:
            px = book * (1 - lat)
            qty = state.qty
            gross = qty * px
            total = gross * (1 - fee)
        row.update(
            status="filled",
            reasons=[],
            qty=qty,
            book_avg_price=book,
            book_mid=est.get("mid"),
            half_spread_bps=est.get("half_spread_bps"),
            impact_bps=est.get("impact_bps"),
            latency_bps=c.latency_slippage_bps,
            fill_price=px,
            gross_quote=gross,
            fee_quote=gross * fee,
            quote_total=total,
        )
        return row
