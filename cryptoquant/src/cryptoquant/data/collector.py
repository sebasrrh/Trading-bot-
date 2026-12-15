"""Live market-data collector (long-running service).

Startup:   market metadata, FX rate and clock sync; REST backfill of the recent window
           for every timeframe so the quality gate can pass immediately.
Streaming: closed candles, trade flow, best bid/ask and a full local order book kept in
           sync from the diff-depth stream (see microstructure/local_book.py).
Recovery:  on every reconnect after the first, candle gaps are repaired over REST;
           incomplete flow bars are rebuilt from REST periodically. The local book is
           discarded on every (re)connect and re-synced from a REST snapshot.
Periodic:  order-book snapshots with metrics, liquidity-gate probes (analysis only),
           metadata and FX refresh, clock sync, heartbeat.

Synchronous REST and DB work runs in worker threads so the stream is never blocked.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe, ms_to_dt, utc_now_ms
from cryptoquant.data.binance import PublicMarketDataClient
from cryptoquant.data.flow import FlowAggregator
from cryptoquant.data.history import HistoryManager
from cryptoquant.data.parsing import AggTrade, BookTicker, OrderBookSnapshot
from cryptoquant.data.quality import assess
from cryptoquant.data.stream import (
    ClosedCandleEvent,
    DepthDiffEvent,
    MarketStream,
    OpenKlineEvent,
    StreamEvent,
    build_stream_url,
)
from cryptoquant.db.models import TradeFlowBarRow
from cryptoquant.db.repository import (
    record_data_quality_event,
    set_state,
    write_candles,
    write_flow_bars,
    write_liquidity_check,
    write_market_metadata,
    write_orderbook_snapshot,
)
from cryptoquant.db.session import session_scope
from cryptoquant.microstructure.book import BookSource, BookView
from cryptoquant.microstructure.gate import (
    GateInput,
    LiquidityGate,
    LiquidityVerdict,
    StreamStatus,
)
from cryptoquant.microstructure.live import sync_book
from cryptoquant.microstructure.local_book import BookState, LocalOrderBook, SnapshotResult
from cryptoquant.microstructure.metrics import book_metrics
from cryptoquant.microstructure.monitor import BookMonitor

log = logging.getLogger(__name__)


@dataclass(slots=True)
class CollectorStats:
    started_at_ms: int = field(default_factory=utc_now_ms)
    closed_candles: dict[str, int] = field(default_factory=dict)
    candles_inserted: int = 0
    agg_trades: int = 0
    flow_bars_written: int = 0
    book_tickers: int = 0
    depth_updates: int = 0
    snapshots_stored: int = 0
    reconnect_repairs: int = 0
    gap_repairs: int = 0
    spread_bps_samples: list[float] = field(default_factory=list)
    book_syncs: int = 0
    book_sync_failures: int = 0
    probes: int = 0
    probe_rejections: int = 0


class LiveCollector:
    def __init__(
        self,
        cfg: AppConfig,
        factory: sessionmaker[Session],
        client: PublicMarketDataClient,
        history: HistoryManager,
    ) -> None:
        self.cfg = cfg
        self._factory = factory
        self._client = client
        self._history = history
        self.stats = CollectorStats()
        self.flow = FlowAggregator(Timeframe.M1)
        self.latest_ticker: BookTicker | None = None
        self.latest_depth: OrderBookSnapshot | None = None  # partial-stream mode only
        lc = cfg.liquidity
        self.book = LocalOrderBook(cfg.market.symbol)
        self.monitor = BookMonitor(
            lc.depth_band_bps, lc.baseline_window_seconds, lc.volatility_window_seconds
        )
        self.gate = LiquidityGate(lc, cfg.costs)
        self._diff_depth = cfg.data.depth_stream == "diff"
        self._sync_task: asyncio.Task[None] | None = None
        self._last_monitor_ms = 0
        self.clock_offset_ms: int | None = None
        self.clock_uncertainty_ms = 0
        self.fx_rate: float | None = None
        self.last_heartbeat: dict[str, Any] | None = None
        self._last_stored_open: dict[Timeframe, int] = {}
        self._stop = asyncio.Event()
        self.stream = MarketStream(
            build_stream_url(
                cfg.data.ws_base_url,
                client.symbol_id,
                cfg.market.timeframes,
                cfg.data.stream_depth_levels,
                diff_depth=cfg.data.depth_stream == "diff",
            ),
            exchange=cfg.market.exchange,
            symbol=cfg.market.symbol,
            on_event=self._on_event,
            on_connect=self._on_connect,
            stale_seconds=cfg.data.stream_stale_seconds,
            max_connection_seconds=cfg.data.ws_max_connection_hours * 3600,
        )

    # ------------------------------------------------------------ startup

    def startup_sync(self) -> None:
        self.refresh_metadata()
        self.refresh_fx()
        self.sync_clock()
        now = utc_now_ms()
        for tf in self.cfg.market.timeframes:
            start = now - (self.cfg.data.min_history_bars + 5) * tf.ms
            rep = self._history.backfill(tf, start, use_archive=False)
            log.info(
                "startup backfill",
                extra={
                    "timeframe": tf.value,
                    "inserted": rep.candles_inserted,
                    "gaps": len(rep.gaps_after),
                },
            )

    def refresh_metadata(self) -> None:
        meta = self._client.fetch_market_metadata()
        with session_scope(self._factory) as s:
            write_market_metadata(
                s,
                meta,
                exchange=self.cfg.market.exchange,
                symbol=self.cfg.market.symbol,
                # Fees are account-specific and need an authenticated call; we record the
                # configured values, labelled as such in docs, never as fetched facts.
                maker_fee_bps=None,
                taker_fee_bps=None,
            )
        if not meta.is_trading:
            log.critical("symbol not trading", extra={"status": meta.status})

    def refresh_fx(self) -> None:
        if self.cfg.account.fx_source != "exchange":
            return
        mid, bt = self._client.fetch_fx_mid()
        self.fx_rate = mid
        with session_scope(self._factory) as s:
            set_state(
                s,
                "fx_rate",
                {
                    "pair": self.cfg.account.fx_symbol,
                    "mid": mid,
                    "bid": bt.bid,
                    "ask": bt.ask,
                    "ts_ms": bt.local_ts_ms,
                },
            )

    def sync_clock(self) -> None:
        cs = self._client.clock_sync()
        self.clock_offset_ms = cs.offset_ms
        self.clock_uncertainty_ms = cs.round_trip_ms // 2
        with session_scope(self._factory) as s:
            set_state(s, "clock_sync", asdict(cs))

    # ------------------------------------------------------------ stream handling

    async def _on_connect(self, n: int) -> None:
        # Diff events sent while disconnected are lost: always rebuild the book.
        self.book.reset()
        if n == 1:
            return
        # Record what the gate says at the moment of reconnection (analysis only).
        verdict = self.check_liquidity(min(self.cfg.liquidity.probe_notionals_quote))
        verdict.checks["event"] = f"reconnect #{n}"
        await asyncio.to_thread(self._store_checks, [verdict], "event")
        # Reconnected: anything closed while we were away must come from REST.
        self.stats.reconnect_repairs += 1
        await asyncio.to_thread(self._repair_recent)

    def _repair_recent(self) -> None:
        now = utc_now_ms()
        for tf in self.cfg.market.timeframes:
            start = now - 50 * tf.ms
            rep = self._history.backfill(tf, start, use_archive=False)
            self.stats.gap_repairs += rep.rest_ranges

    async def _on_event(self, ev: StreamEvent) -> None:
        if isinstance(ev, ClosedCandleEvent):
            await self._on_closed_candle(ev)
        elif isinstance(ev, AggTrade):
            self.stats.agg_trades += 1
            self.flow.add(ev)
            done = self.flow.drain()
            if done:
                n = await asyncio.to_thread(self._write_flow, done)
                self.stats.flow_bars_written += n
            self.monitor.add_trade(ev, utc_now_ms())
        elif isinstance(ev, BookTicker):
            self.stats.book_tickers += 1
            self.latest_ticker = ev
            self.monitor.add_ticker(ev)
        elif isinstance(ev, DepthDiffEvent):
            self.stats.depth_updates += 1
            self.book.on_event(ev)
            if self.book.needs_snapshot:
                self._ensure_sync()
            elif self.book.state is BookState.LIVE:
                self._sample_book()
        elif isinstance(ev, OrderBookSnapshot):
            self.stats.depth_updates += 1
            self.latest_depth = ev
            self._sample_book()
        elif isinstance(ev, OpenKlineEvent):
            pass

    # ------------------------------------------------------------ order book

    def current_view(self) -> BookView | None:
        """The freshest observed book, or None. Never a modelled book."""
        if self._diff_depth:
            return self.book.view()
        if self.latest_depth is None:
            return None
        return BookView.from_snapshot(self.latest_depth, BookSource.PARTIAL_STREAM)

    def _sample_book(self) -> None:
        # The monitor needs a few samples a second, not every 100 ms update.
        now = utc_now_ms()
        if now - self._last_monitor_ms < 500:
            return
        view = self.current_view()
        if view is not None:
            self._last_monitor_ms = now
            self.monitor.add_book(view)

    def _ensure_sync(self) -> None:
        if self._sync_task is None or self._sync_task.done():
            self._sync_task = asyncio.create_task(self._sync_book(), name="book_sync")

    async def _sync_book(self) -> None:
        result = await sync_book(
            self.book, self._client, self.cfg.liquidity.snapshot_levels, self._stop
        )
        if result is SnapshotResult.APPLIED:
            self.stats.book_syncs += 1
            log.info("local order book synced", extra={"update_id": self.book.update_id})
            await asyncio.to_thread(
                self._record_book_event, "book_synced", {"update_id": self.book.update_id}
            )
        else:
            self.stats.book_sync_failures += 1
            await asyncio.to_thread(
                self._record_book_event, "book_sync_failed", {"last_result": result.value}
            )

    def _record_book_event(self, issue: str, details: dict[str, Any]) -> None:
        with session_scope(self._factory) as s:
            record_data_quality_event(
                s,
                issue,
                source="local_book",
                symbol=self.cfg.market.symbol,
                details={
                    **details,
                    "gaps_detected": self.book.gaps_detected,
                    "corruptions": self.book.corruptions_detected,
                },
            )

    def check_liquidity(self, quote_notional: float, now_ms: int | None = None) -> LiquidityVerdict:
        """Run the liquidity gate on the current observed book (fails closed)."""
        now = utc_now_ms() if now_ms is None else now_ms
        try:
            view = self.current_view()
        except Exception:  # reading the book must never let a trade through
            log.exception("order book view failed: treated as no book")
            view = None
        return self.gate.evaluate(
            GateInput(
                now_ms=now,
                quote_notional=quote_notional,
                view=view,
                stream=StreamStatus(self.stream.connected, self.stream.last_message_local_ms),
                book_state=self.book.state.value if self._diff_depth else None,
                ticker=self.latest_ticker,
                monitor=self.monitor.stats(now),
            )
        )

    def probe_liquidity(self) -> None:
        """Evaluate the gate for hypothetical sizes and store the verdicts (analysis
        only: probes never become orders)."""
        verdicts = [self.check_liquidity(n) for n in self.cfg.liquidity.probe_notionals_quote]
        self._store_checks(verdicts, "probe")

    def _store_checks(self, verdicts: list[LiquidityVerdict], purpose: str) -> None:
        view = self.current_view()
        with session_scope(self._factory) as s:
            for v in verdicts:
                write_liquidity_check(
                    s,
                    v,
                    symbol=self.cfg.market.symbol,
                    purpose=purpose,
                    book_update_id=view.update_id if view else None,
                )
        self.stats.probes += len(verdicts)
        self.stats.probe_rejections += sum(not v.ok for v in verdicts)

    def _write_flow(self, bars: list[Any]) -> int:
        with session_scope(self._factory) as s:
            return write_flow_bars(
                s,
                bars,
                exchange=self.cfg.market.exchange,
                symbol=self.cfg.market.symbol,
                interval="1m",
            )

    async def _on_closed_candle(self, ev: ClosedCandleEvent) -> None:
        c = ev.candle
        tf = c.timeframe
        self.stats.closed_candles[tf.value] = self.stats.closed_candles.get(tf.value, 0) + 1

        def store() -> int:
            with session_scope(self._factory) as s:
                return write_candles(s, [c], "ws").inserted

        self.stats.candles_inserted += await asyncio.to_thread(store)
        prev = self._last_stored_open.get(tf)
        self._last_stored_open[tf] = c.open_time_ms
        if prev is not None and c.open_time_ms - prev > tf.ms:
            log.warning(
                "candle gap in stream, repairing",
                extra={"timeframe": tf.value, "missing_bars": (c.open_time_ms - prev) // tf.ms - 1},
            )
            await asyncio.to_thread(self._history.reconcile_gaps, tf, prev, c.open_time_ms)

    # ------------------------------------------------------------ periodic jobs

    async def _every(self, seconds: float, fn: Any, name: str) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=seconds)
                return
            except TimeoutError:
                pass
            try:
                await asyncio.to_thread(fn)
            except Exception:
                log.exception("periodic job failed", extra={"job": name})

    def snapshot_orderbook(self) -> None:
        """Persist the observed book with metrics. Falls back to a REST snapshot (also
        observed, labelled ``rest_snapshot``) when the local book is unavailable."""
        lc = self.cfg.liquidity
        view = self.current_view()
        if (
            view is not None
            and min(view.bid_coverage_bps, view.ask_coverage_bps) < (lc.min_coverage_bps)
            and self._diff_depth
        ):
            # Price drifted toward the edge of the snapshot range: refresh the book.
            log.info(
                "local book coverage low: resync",
                extra={"coverage_bps": [view.bid_coverage_bps, view.ask_coverage_bps]},
            )
            self.book.reset()
        max_age = lc.max_book_age_ms
        if view is None or utc_now_ms() - view.local_ts_ms > max_age:
            view = BookView.from_snapshot(self._client.fetch_order_book(lc.snapshot_levels))
        self.stats.spread_bps_samples.append(view.spread_bps)
        metrics = book_metrics(
            view,
            bands_bps=lc.depth_bands_bps,
            levels=lc.depth_levels,
            concentration_band_bps=lc.depth_band_bps,
            vw_spread_notionals=lc.probe_notionals_quote,
        )
        ms = self.monitor.stats(utc_now_ms())
        metrics["flow"] = {
            "window_s": self.monitor.flow_ms // 1000,
            "ofi_base": ms.ofi_base,
            "trades_per_second": ms.trades_per_second,
            "taker_buy_base": ms.taker_buy_base,
            "taker_sell_base": ms.taker_sell_base,
            "cvd_base_since_start": ms.cvd_base,
        }
        metrics["book_state"] = self.book.state.value if self._diff_depth else None
        with session_scope(self._factory) as s:
            write_orderbook_snapshot(
                s,
                view,
                exchange=self.cfg.market.exchange,
                band_bps=lc.depth_band_bps,
                store_levels=lc.store_levels,
                metrics=metrics,
            )
        self.stats.snapshots_stored += 1

    def repair_incomplete_flow(self) -> None:
        now = utc_now_ms()
        cutoff = now - 3 * 60_000  # leave the newest minutes to the stream
        with session_scope(self._factory) as s:
            rows = (
                s.execute(
                    select(TradeFlowBarRow.bucket_start_ms)
                    .where(
                        TradeFlowBarRow.symbol == self.cfg.market.symbol,
                        TradeFlowBarRow.complete.is_(False),
                        TradeFlowBarRow.bucket_start_ms < cutoff,
                        TradeFlowBarRow.bucket_start_ms > now - 6 * 3600_000,
                    )
                    .order_by(TradeFlowBarRow.bucket_start_ms)
                )
                .scalars()
                .all()
            )
        if rows:
            self._history.repair_flow_rest(rows[0], rows[-1] + 60_000)

    def heartbeat(self) -> dict[str, Any]:
        now = utc_now_ms()
        with session_scope(self._factory) as s:
            report = assess(
                s,
                self.cfg,
                now,
                clock_offset_ms=self.clock_offset_ms,
                clock_uncertainty_ms=self.clock_uncertainty_ms,
                orderbook_ts_ms=view.local_ts_ms if (view := self.current_view()) else None,
                require_orderbook=True,
            )
            hb = {
                "ts": ms_to_dt(now).isoformat(),
                "stream_messages": self.stream.messages,
                "stream_connections": self.stream.connections,
                "invalid_messages": self.stream.invalid_messages,
                "last_message_age_ms": (now - self.stream.last_message_local_ms)
                if self.stream.last_message_local_ms
                else None,
                "quality_ok": report.ok,
                "rejection_codes": report.rejection_codes,
                "spread_bps": self.latest_ticker.spread_bps if self.latest_ticker else None,
                "fx_rate": self.fx_rate,
                "book_state": self.book.state.value if self._diff_depth else None,
                "book_update_id": self.book.update_id,
                "book_gaps_detected": self.book.gaps_detected,
            }
            set_state(s, "collector_heartbeat", hb)
        self.last_heartbeat = hb
        return hb

    # ------------------------------------------------------------ run

    async def run(self, duration_seconds: float | None = None) -> CollectorStats:
        await asyncio.to_thread(self.startup_sync)
        d = self.cfg.data
        tasks = [
            asyncio.create_task(self.stream.run(self._stop), name="stream"),
            asyncio.create_task(
                self._every(
                    d.orderbook_snapshot_interval_seconds, self.snapshot_orderbook, "orderbook"
                )
            ),
            asyncio.create_task(
                self._every(
                    self.cfg.liquidity.probe_interval_seconds,
                    self.probe_liquidity,
                    "liquidity_probe",
                )
            ),
            asyncio.create_task(
                self._every(d.metadata_refresh_minutes * 60, self.refresh_metadata, "metadata")
            ),
            asyncio.create_task(self._every(d.fx_refresh_minutes * 60, self.refresh_fx, "fx")),
            asyncio.create_task(self._every(300, self.sync_clock, "clock")),
            asyncio.create_task(self._every(300, self.repair_incomplete_flow, "flow_repair")),
            asyncio.create_task(self._every(10, self.heartbeat, "heartbeat")),
        ]
        try:
            if duration_seconds is None:
                await self._stop.wait()
            else:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), timeout=duration_seconds)
        finally:
            self._stop.set()
            await asyncio.gather(*tasks, return_exceptions=True)
            leftover = self.flow.flush_all()  # open bars are stored as incomplete
            if leftover:
                self.stats.flow_bars_written += await asyncio.to_thread(self._write_flow, leftover)
        return self.stats

    def stop(self) -> None:
        self._stop.set()
