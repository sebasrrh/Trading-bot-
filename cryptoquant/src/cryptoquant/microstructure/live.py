"""Live order-book session (stream + local book + monitor + gate) and book validation.

Used by the ``liquidity-check`` and ``orderbook-validate`` commands; the long-running
collector shares :func:`sync_book`.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import utc_now_ms
from cryptoquant.data.binance import PublicMarketDataClient
from cryptoquant.data.parsing import AggTrade, BookTicker
from cryptoquant.data.stream import DepthDiffEvent, MarketStream, StreamEvent, build_stream_url
from cryptoquant.microstructure.book import BookView
from cryptoquant.microstructure.gate import GateInput, LiquidityGate, LiquidityVerdict, StreamStatus
from cryptoquant.microstructure.local_book import BookState, LocalOrderBook, SnapshotResult
from cryptoquant.microstructure.monitor import BookMonitor

log = logging.getLogger(__name__)


async def sync_book(
    book: LocalOrderBook,
    client: PublicMarketDataClient,
    levels: int,
    stop: asyncio.Event | None = None,
    attempts: int = 5,
) -> SnapshotResult:
    """Steps 2-3 of Binance's local order book procedure, retried a few times."""
    result = SnapshotResult.NO_EVENTS_YET
    for _ in range(attempts):
        if stop is not None and stop.is_set():
            break
        if book.state is BookState.LIVE:
            return SnapshotResult.APPLIED
        if not book.needs_snapshot:
            await asyncio.sleep(0.2)  # wait for the first buffered event
            continue
        try:
            snap = await asyncio.to_thread(client.fetch_order_book, levels)
        except Exception:
            log.exception("order book snapshot fetch failed")
            await asyncio.sleep(1.0)
            continue
        result = book.apply_snapshot(snap)
        if result is SnapshotResult.APPLIED:
            return result
        await asyncio.sleep(0.5)
    return result


@dataclass
class ValidationResult:
    """Primary book vs a freshly seeded book after both reached the same update id."""

    at_ms: int
    update_id: int
    compared_levels: int
    mismatched_levels: int
    best_bid_equal: bool
    best_ask_equal: bool
    primary_coverage_bps: tuple[float, float]
    examples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.mismatched_levels == 0 and self.best_bid_equal and self.best_ask_equal


def compare_books(primary: BookView, fresh: BookView, now_ms: int) -> ValidationResult:
    """Compare every price level inside BOTH trusted ranges (absent = quantity 0)."""
    lo = max(primary.bid_floor, fresh.bid_floor)
    hi = min(primary.ask_ceiling, fresh.ask_ceiling)
    mism: list[dict[str, Any]] = []
    compared = 0
    for side, a_levels, b_levels in (
        ("bid", primary.bids, fresh.bids),
        ("ask", primary.asks, fresh.asks),
    ):
        a = {lv.price: lv.qty for lv in a_levels if lo <= lv.price <= hi}
        b = {lv.price: lv.qty for lv in b_levels if lo <= lv.price <= hi}
        for price in a.keys() | b.keys():
            compared += 1
            if a.get(price, 0.0) != b.get(price, 0.0):
                mism.append(
                    {"side": side, "price": price, "primary": a.get(price), "fresh": b.get(price)}
                )
    return ValidationResult(
        at_ms=now_ms,
        update_id=primary.update_id or -1,
        compared_levels=compared,
        mismatched_levels=len(mism),
        best_bid_equal=primary.best_bid == fresh.best_bid,
        best_ask_equal=primary.best_ask == fresh.best_ask,
        primary_coverage_bps=(primary.bid_coverage_bps, primary.ask_coverage_bps),
        examples=mism[:5],
    )


class BookSession:
    """A minimal live session: depth, best quotes and trades for one symbol."""

    def __init__(self, cfg: AppConfig, client: PublicMarketDataClient) -> None:
        self.cfg = cfg
        self.client = client
        lc = cfg.liquidity
        self.book = LocalOrderBook(cfg.market.symbol)
        self.monitor = BookMonitor(
            lc.depth_band_bps, lc.baseline_window_seconds, lc.volatility_window_seconds
        )
        self.gate = LiquidityGate(lc, cfg.costs)
        self.latest_ticker: BookTicker | None = None
        self.stop_event = asyncio.Event()
        self._last_sample_ms = 0
        self._sync_task: asyncio.Task[SnapshotResult] | None = None
        # Fresh books seeded during validation; they receive the same events.
        self._shadows: list[LocalOrderBook] = []
        self.stream = MarketStream(
            build_stream_url(cfg.data.ws_base_url, client.symbol_id, (), 20, diff_depth=True),
            exchange=cfg.market.exchange,
            symbol=cfg.market.symbol,
            on_event=self._on_event,
            on_connect=self._on_connect,
            stale_seconds=cfg.data.stream_stale_seconds,
        )

    async def _on_connect(self, _n: int) -> None:
        self.book.reset()
        self._shadows.clear()

    async def _on_event(self, ev: StreamEvent) -> None:
        now = utc_now_ms()
        if isinstance(ev, DepthDiffEvent):
            self.book.on_event(ev)
            for shadow in self._shadows:
                shadow.on_event(ev)
            if self.book.needs_snapshot and (self._sync_task is None or self._sync_task.done()):
                self._sync_task = asyncio.create_task(
                    sync_book(
                        self.book, self.client, self.cfg.liquidity.snapshot_levels, self.stop_event
                    )
                )
            if self.book.state is BookState.LIVE and now - self._last_sample_ms >= 500:
                view = self.book.view()
                if view is not None:
                    self._last_sample_ms = now
                    self.monitor.add_book(view)
        elif isinstance(ev, BookTicker):
            self.latest_ticker = ev
            self.monitor.add_ticker(ev)
        elif isinstance(ev, AggTrade):
            self.monitor.add_trade(ev, now)

    def check(self, quote_notional: float) -> LiquidityVerdict:
        now = utc_now_ms()
        return self.gate.evaluate(
            GateInput(
                now_ms=now,
                quote_notional=quote_notional,
                view=self.book.view(),
                stream=StreamStatus(self.stream.connected, self.stream.last_message_local_ms),
                book_state=self.book.state.value,
                ticker=self.latest_ticker,
                monitor=self.monitor.stats(now),
            )
        )

    async def validate_once(self, timeout_s: float = 10.0) -> ValidationResult | None:
        """Seed a fresh book from a new REST snapshot, let both books process the same
        events, and compare them once their update ids are equal."""
        shadow = LocalOrderBook(self.cfg.market.symbol)
        shadow.reset()
        self._shadows.append(shadow)
        try:
            res = await sync_book(
                shadow, self.client, self.cfg.liquidity.snapshot_levels, self.stop_event
            )
            if res is not SnapshotResult.APPLIED:
                return None
            deadline = asyncio.get_running_loop().time() + timeout_s
            while asyncio.get_running_loop().time() < deadline:
                if (
                    self.book.state is BookState.LIVE
                    and shadow.state is BookState.LIVE
                    and self.book.update_id == shadow.update_id
                ):
                    a, b = self.book.view(), shadow.view()
                    if a is not None and b is not None:
                        return compare_books(a, b, utc_now_ms())
                await asyncio.sleep(0.01)
            return None
        finally:
            self._shadows.remove(shadow)

    async def run(self) -> None:
        await self.stream.run(self.stop_event)

    def stop(self) -> None:
        self.stop_event.set()
