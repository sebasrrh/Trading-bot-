"""Liquidity gate: an independent veto over every potential paper order.

The gate answers one question for a proposed marketable order: "is the observed market,
right now, liquid and orderly enough to enter AND later exit this size at a cost we can
measure?" Any failed or impossible check is a veto. It fails closed:

* no observed book, a book that is not in sync, stale, incomplete or not covering the
  band, a silent or disconnected stream, or no baseline to judge "abnormal" -> veto;
* any exception inside the gate -> veto with ``gate_error``.

The gate only accepts observed books (:class:`BookView`). There is deliberately no way
to pass it a modelled or historical book: historical trades are costed with the
modelled cost path instead and are never "validated" against today's liquidity.

The gate never sizes, places or modifies orders. A pass is necessary, not sufficient:
the risk engine and the decision engine still decide.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from cryptoquant.config import CostConfig, LiquidityConfig
from cryptoquant.data.parsing import BookTicker
from cryptoquant.microstructure.book import BookView
from cryptoquant.microstructure.costs import RoundTripCost, observed_round_trip
from cryptoquant.microstructure.impact import FillEstimate, walk_book
from cryptoquant.microstructure.monitor import MonitorStats

log = logging.getLogger(__name__)


class LiquidityReason(StrEnum):
    NO_BOOK = "no_book"
    BOOK_NOT_SYNCED = "book_not_synced"
    STALE_BOOK = "stale_book"
    STREAM_DISCONNECTED = "stream_disconnected"
    STREAM_SILENT = "stream_silent"
    INCOMPLETE_BOOK = "incomplete_book"  # fewer levels than required
    INSUFFICIENT_COVERAGE = "insufficient_coverage"  # band beyond the known book
    WIDE_SPREAD = "wide_spread"
    ABNORMAL_SPREAD = "abnormal_spread"
    THIN_BOOK = "thin_book"
    DEPTH_COLLAPSE = "depth_collapse"
    ORDER_TOO_LARGE = "order_too_large"  # participation of band depth
    INSUFFICIENT_VISIBLE_DEPTH = "insufficient_visible_depth"  # walk left the known book
    EXCESSIVE_SLIPPAGE = "excessive_slippage"
    VOLATILE_BOOK = "volatile_book"
    TICKER_DIVERGENCE = "ticker_divergence"
    NO_BASELINE = "no_baseline"
    GATE_ERROR = "gate_error"


@dataclass(frozen=True, slots=True)
class StreamStatus:
    connected: bool
    last_message_local_ms: int | None


@dataclass(frozen=True, slots=True)
class GateInput:
    now_ms: int
    quote_notional: float
    view: BookView | None
    stream: StreamStatus | None  # None: one-off REST check without a stream
    book_state: str | None = None  # LocalOrderBook.state when the view comes from it
    ticker: BookTicker | None = None
    monitor: MonitorStats | None = None
    side: Literal["buy"] = "buy"  # spot long only: entries are buys, exits sells


@dataclass(frozen=True)
class LiquidityVerdict:
    ok: bool
    reasons: tuple[LiquidityReason, ...]
    evaluated_at_ms: int
    quote_notional: float
    data_basis: Literal["observed"] = "observed"
    book_source: str | None = None
    book_age_ms: int | None = None
    checks: dict[str, Any] = field(default_factory=dict)
    entry: FillEstimate | None = None
    exit: FillEstimate | None = None
    cost: RoundTripCost | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reasons": [r.value for r in self.reasons],
            "evaluated_at_ms": self.evaluated_at_ms,
            "quote_notional": self.quote_notional,
            "data_basis": self.data_basis,
            "book_source": self.book_source,
            "book_age_ms": self.book_age_ms,
            "checks": self.checks,
            "entry": self.entry.as_dict() if self.entry else None,
            "exit": self.exit.as_dict() if self.exit else None,
            "cost": self.cost.as_dict() if self.cost else None,
        }


class LiquidityGate:
    def __init__(self, cfg: LiquidityConfig, costs: CostConfig) -> None:
        self.cfg = cfg
        self.costs = costs

    def evaluate(self, inp: GateInput) -> LiquidityVerdict:
        try:
            return self._evaluate(inp)
        except Exception as exc:  # fail closed on anything unexpected
            log.exception("liquidity gate error")
            return LiquidityVerdict(
                ok=False,
                reasons=(LiquidityReason.GATE_ERROR,),
                evaluated_at_ms=inp.now_ms,
                quote_notional=inp.quote_notional,
                checks={"error": f"{type(exc).__name__}: {exc}"},
            )

    def _evaluate(self, inp: GateInput) -> LiquidityVerdict:
        reasons: list[LiquidityReason] = []
        checks: dict[str, Any] = {}
        self._check_connectivity(inp, reasons, checks)
        view = inp.view
        if view is None:
            reasons.append(LiquidityReason.NO_BOOK)
            return self._verdict(inp, reasons, checks)
        self._check_book(inp, view, reasons, checks)
        bid_d, ask_d = self._check_depth(inp, view, reasons, checks)
        self._check_baseline(inp, view.spread_bps, (bid_d, ask_d), reasons, checks)
        entry, exit_, cost = self._check_costs(inp, view, reasons, checks)
        return self._verdict(inp, reasons, checks, entry=entry, exit_=exit_, cost=cost)

    def _check_connectivity(
        self, inp: GateInput, reasons: list[LiquidityReason], checks: dict[str, Any]
    ) -> None:
        if inp.stream is not None:
            checks["stream_connected"] = inp.stream.connected
            if not inp.stream.connected:
                reasons.append(LiquidityReason.STREAM_DISCONNECTED)
            last = inp.stream.last_message_local_ms
            silence = None if last is None else inp.now_ms - last
            checks["stream_silence_ms"] = silence
            if silence is None or silence > self.cfg.max_stream_silence_ms:
                reasons.append(LiquidityReason.STREAM_SILENT)
        if inp.book_state is not None:
            checks["book_state"] = inp.book_state
            if inp.book_state != "live":
                reasons.append(LiquidityReason.BOOK_NOT_SYNCED)

    def _check_book(
        self,
        inp: GateInput,
        view: BookView,
        reasons: list[LiquidityReason],
        checks: dict[str, Any],
    ) -> None:
        c = self.cfg
        age = view.age_ms(inp.now_ms)
        checks["book_age_ms"] = age
        if age > c.max_book_age_ms or age < -1000:  # future-dated = clock problem
            reasons.append(LiquidityReason.STALE_BOOK)
        checks["levels"] = [len(view.bids), len(view.asks)]
        if min(len(view.bids), len(view.asks)) < c.min_levels_per_side:
            reasons.append(LiquidityReason.INCOMPLETE_BOOK)
        checks["coverage_bps"] = [view.bid_coverage_bps, view.ask_coverage_bps]
        if not all(view.covers(c.depth_band_bps)):
            reasons.append(LiquidityReason.INSUFFICIENT_COVERAGE)
        spread = view.spread_bps
        checks["spread_bps"] = spread
        if spread > c.max_spread_bps:
            reasons.append(LiquidityReason.WIDE_SPREAD)
        t = inp.ticker
        if t is not None and inp.now_ms - t.local_ts_ms <= c.max_book_age_ms:
            div = max(abs(t.bid - view.best_bid), abs(t.ask - view.best_ask))
            div_bps = div / view.mid * 1e4
            checks["ticker_divergence_bps"] = div_bps
            if div_bps > c.max_ticker_book_divergence_bps:
                reasons.append(LiquidityReason.TICKER_DIVERGENCE)

    def _check_depth(
        self,
        inp: GateInput,
        view: BookView,
        reasons: list[LiquidityReason],
        checks: dict[str, Any],
    ) -> tuple[float, float]:
        c = self.cfg
        bid_d, ask_d = view.depth_within(c.depth_band_bps)
        checks["band_depth_quote"] = [bid_d, ask_d]
        # Exits sell into bids, entries buy from asks: both sides must be deep enough.
        if min(bid_d, ask_d) < c.min_depth_quote:
            reasons.append(LiquidityReason.THIN_BOOK)
        participation = inp.quote_notional / max(min(bid_d, ask_d), 1e-12)
        checks["participation_of_band_depth"] = participation
        if participation > c.max_participation_of_depth:
            reasons.append(LiquidityReason.ORDER_TOO_LARGE)
        return bid_d, ask_d

    def _check_baseline(
        self,
        inp: GateInput,
        spread: float,
        band_depth: tuple[float, float],
        reasons: list[LiquidityReason],
        checks: dict[str, Any],
    ) -> None:
        c = self.cfg
        bid_d, ask_d = band_depth
        m = inp.monitor
        checks["baseline_samples"] = 0 if m is None else m.samples
        if m is None or m.samples < c.min_baseline_samples:
            # Without a baseline "abnormal" cannot be judged: fail closed.
            reasons.append(LiquidityReason.NO_BASELINE)
            return
        checks["median_spread_bps"] = m.median_spread_bps
        checks["mid_range_bps"] = m.mid_range_bps
        if m.median_spread_bps is not None and spread > max(
            c.abnormal_spread_floor_bps, c.abnormal_spread_multiple * m.median_spread_bps
        ):
            reasons.append(LiquidityReason.ABNORMAL_SPREAD)
        if m.median_bid_depth and m.median_ask_depth:
            ratio = min(bid_d / m.median_bid_depth, ask_d / m.median_ask_depth)
            checks["depth_vs_median"] = ratio
            if ratio < c.depth_collapse_fraction:
                reasons.append(LiquidityReason.DEPTH_COLLAPSE)
        if m.mid_range_bps is None or m.mid_range_bps > c.max_mid_range_bps:
            reasons.append(LiquidityReason.VOLATILE_BOOK)

    def _check_costs(
        self,
        inp: GateInput,
        view: BookView,
        reasons: list[LiquidityReason],
        checks: dict[str, Any],
    ) -> tuple[FillEstimate, FillEstimate, RoundTripCost | None]:
        entry = walk_book(view, "buy", inp.quote_notional)
        exit_ = walk_book(view, "sell", inp.quote_notional)
        if not (entry.complete and exit_.complete):
            reasons.append(LiquidityReason.INSUFFICIENT_VISIBLE_DEPTH)
            return entry, exit_, None
        worst = max(entry.book_cost_bps or 0.0, exit_.book_cost_bps or 0.0)
        checks["max_side_book_cost_bps"] = worst
        if worst > self.cfg.max_slippage_bps:
            reasons.append(LiquidityReason.EXCESSIVE_SLIPPAGE)
        return entry, exit_, observed_round_trip(entry, exit_, self.costs)

    def _verdict(
        self,
        inp: GateInput,
        reasons: list[LiquidityReason],
        checks: dict[str, Any],
        *,
        entry: FillEstimate | None = None,
        exit_: FillEstimate | None = None,
        cost: RoundTripCost | None = None,
    ) -> LiquidityVerdict:
        unique = tuple(dict.fromkeys(reasons))
        view = inp.view
        return LiquidityVerdict(
            ok=not unique,
            reasons=unique,
            evaluated_at_ms=inp.now_ms,
            quote_notional=inp.quote_notional,
            book_source=view.source.value if view else None,
            book_age_ms=view.age_ms(inp.now_ms) if view else None,
            checks=checks,
            entry=entry,
            exit=exit_,
            cost=cost,
        )
