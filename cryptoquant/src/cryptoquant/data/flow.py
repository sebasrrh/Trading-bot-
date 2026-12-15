"""Aggregate public trades into fixed-interval taker-flow bars (CVD inputs).

Taker side: ``m`` (buyer is maker) True means the aggressive order was a SELL.
Verified on real data (2026-12-01): summing quantities with m=False per 15m window
reproduces the kline "taker buy base volume" exactly.

A bar is marked ``complete`` only when (a) a later trade proved the interval ended and
(b) aggregate trade ids inside it were contiguous. Gaps make a bar incomplete; they are
reported, never papered over.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from cryptoquant.core.timeutils import Timeframe, floor_to_timeframe
from cryptoquant.data.parsing import AggTrade


@dataclass(slots=True)
class FlowBar:
    bucket_start_ms: int
    taker_buy_base: float = 0.0
    taker_sell_base: float = 0.0
    taker_buy_quote: float = 0.0
    taker_sell_quote: float = 0.0
    trade_count: int = 0  # underlying trades (l - f + 1), comparable to kline "n"
    agg_count: int = 0
    first_agg_id: int | None = None
    last_agg_id: int | None = None
    contiguous: bool = True
    complete: bool = False

    @property
    def delta_base(self) -> float:
        """Signed taker volume (buy - sell): one bar's contribution to CVD."""
        return self.taker_buy_base - self.taker_sell_base

    def add(self, t: AggTrade) -> None:
        if self.last_agg_id is not None and t.agg_id != self.last_agg_id + 1:
            self.contiguous = False
        if self.first_agg_id is None:
            self.first_agg_id = t.agg_id
        self.last_agg_id = t.agg_id
        notional = t.price * t.qty
        if t.taker_is_buyer:
            self.taker_buy_base += t.qty
            self.taker_buy_quote += notional
        else:
            self.taker_sell_base += t.qty
            self.taker_sell_quote += notional
        self.trade_count += t.last_trade_id - t.first_trade_id + 1
        self.agg_count += 1


@dataclass(slots=True)
class FlowAggregator:
    """Streaming aggregator. Feed trades in order; collect finished bars with ``drain``."""

    interval: Timeframe = Timeframe.M1
    # True only when the first trade fed is known to be the first trade of its bucket
    # (archive day files, REST pages requested from a bucket boundary). A live stream
    # joins mid-bucket, so its first bar is missing trades and must stay incomplete.
    start_proven: bool = False
    _open: dict[int, FlowBar] = field(default_factory=dict)
    _done: list[FlowBar] = field(default_factory=list)
    _last_agg_id: int | None = None
    gaps_detected: int = 0
    out_of_order: int = 0

    def add(self, t: AggTrade) -> None:
        if self._last_agg_id is not None:
            if t.agg_id <= self._last_agg_id:
                self.out_of_order += 1  # duplicate or replay: ignore
                return
            if t.agg_id != self._last_agg_id + 1:
                self.gaps_detected += 1
                for bar in self._open.values():
                    bar.contiguous = False
        bucket = floor_to_timeframe(t.ts_ms, self.interval)
        # A trade in a later bucket proves earlier buckets ended.
        for start in sorted(b for b in self._open if b < bucket):
            bar = self._open.pop(start)
            bar.complete = bar.contiguous
            self._done.append(bar)
        existing = self._open.get(bucket)
        if existing is not None:
            bar = existing
        else:
            bar = FlowBar(bucket)
            if self._last_agg_id is None and not self.start_proven:
                bar.contiguous = False  # we may have joined mid-bucket
            elif self._last_agg_id is not None and t.agg_id != self._last_agg_id + 1:
                bar.contiguous = False
            self._open[bucket] = bar
        bar.add(t)
        self._last_agg_id = t.agg_id

    def extend(self, trades: Iterable[AggTrade]) -> None:
        for t in trades:
            self.add(t)

    def drain(self) -> list[FlowBar]:
        done, self._done = self._done, []
        return done

    def flush_all(self) -> list[FlowBar]:
        """End of input: open bars are returned as INCOMPLETE (end not proven)."""
        rest = [self._open.pop(k) for k in sorted(self._open)]
        return self.drain() + rest
