"""Full local order book kept in sync from the diff-depth stream.

Implements the procedure in Binance's official "How to manage a local order book
correctly" (web-socket-streams.md):

1. Buffer diff events; note ``U`` of the first one.
2. Fetch a REST snapshot. If its ``lastUpdateId`` < first buffered ``U``, fetch again.
3. Drop buffered events with ``u <= lastUpdateId``; the first remaining event must
   contain ``lastUpdateId + 1`` in ``[U; u]``.
4. Apply events in order. An event with ``u`` below the book's id is ignored; an event
   with ``U > id + 1`` means updates were missed: the book is discarded and rebuilt.

Additional safety rules (ours):

* After a disconnect the book is discarded: events sent while we were away are gone.
* A crossed or locked book after an update is treated as corruption (desync).
* Public methods hold one lock: the collector reads views from worker threads while
  the event loop applies updates (a real race, found in a live run).
* Levels the snapshot did not include are *unknown*; the docs warn they are only learnt
  if they change. The trusted range (``bid_floor``..``ask_ceiling``) is fixed by the
  snapshot, and views expose only levels inside it.
"""

from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from cryptoquant.data.parsing import BookLevel, OrderBookSnapshot
from cryptoquant.data.stream import DepthDiffEvent
from cryptoquant.microstructure.book import BookSource, BookView

log = logging.getLogger(__name__)


def _locked[F: Callable[..., Any]](fn: F) -> F:
    @functools.wraps(fn)
    def wrapper(self: LocalOrderBook, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return fn(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


class BookState(StrEnum):
    EMPTY = "empty"  # nothing received yet
    SYNCING = "syncing"  # buffering, waiting for a snapshot
    LIVE = "live"  # in sync: usable
    DESYNCED = "desynced"  # gap, corruption or disconnect: unusable until resynced


class SnapshotResult(StrEnum):
    APPLIED = "applied"
    NO_EVENTS_YET = "no_events_yet"  # step 1 not done: wait for a diff event
    SNAPSHOT_TOO_OLD = "snapshot_too_old"  # step 2: fetch again
    GAP_AFTER_SNAPSHOT = "gap_after_snapshot"  # buffer does not connect: restart


class LocalOrderBook:
    def __init__(self, symbol: str, max_buffer: int = 5_000) -> None:
        self.symbol = symbol
        self.max_buffer = max_buffer
        self.state = BookState.EMPTY
        self.update_id: int | None = None
        self._bids: dict[float, float] = {}
        self._asks: dict[float, float] = {}
        self.bid_floor = 0.0
        self.ask_ceiling = float("inf")
        self._buffer: list[DepthDiffEvent] = []
        self.last_event_ms: int | None = None
        self.last_local_ms: int | None = None
        self.synced_at_ms: int | None = None
        # Counters for monitoring.
        self.events_applied = 0
        self.events_ignored = 0
        self.gaps_detected = 0
        self.corruptions_detected = 0
        self.syncs = 0
        self.buffer_overflows = 0
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- lifecycle

    def _discard(self, state: BookState) -> None:
        self._bids.clear()
        self._asks.clear()
        self.update_id = None
        self.state = state

    @_locked
    def reset(self) -> None:
        """Start (re)building: used at connect and after any desync."""
        self._discard(BookState.SYNCING)
        self._buffer.clear()

    @_locked
    def mark_disconnected(self) -> None:
        self._discard(BookState.DESYNCED)
        self._buffer.clear()

    @property
    def needs_snapshot(self) -> bool:
        with self._lock:
            return self.state in (BookState.SYNCING, BookState.DESYNCED) and bool(self._buffer)

    # ---------------------------------------------------------------- events

    @_locked
    def on_event(self, ev: DepthDiffEvent) -> None:
        self.last_event_ms = ev.event_ms
        self.last_local_ms = ev.local_ts_ms
        if self.state is BookState.LIVE:
            self._apply(ev)
            return
        if self.state is BookState.EMPTY:
            self.state = BookState.SYNCING
        self._buffer.append(ev)
        if len(self._buffer) > self.max_buffer:
            # A snapshot that never arrives must not grow memory without bound; the
            # oldest events are useless once a newer snapshot is needed anyway.
            self._buffer = self._buffer[-self.max_buffer :]
            self.buffer_overflows += 1

    @_locked
    def apply_snapshot(self, snap: OrderBookSnapshot) -> SnapshotResult:
        if not self._buffer:
            return SnapshotResult.NO_EVENTS_YET
        last_id = snap.last_update_id
        if last_id is None:
            raise ValueError("snapshot without lastUpdateId cannot sync a local book")
        if last_id < self._buffer[0].first_update_id:
            return SnapshotResult.SNAPSHOT_TOO_OLD
        pending = [ev for ev in self._buffer if ev.final_update_id > last_id]
        if pending and pending[0].first_update_id > last_id + 1:
            self.gaps_detected += 1
            self.reset()
            return SnapshotResult.GAP_AFTER_SNAPSHOT
        self._bids = {lv.price: lv.qty for lv in snap.bids}
        self._asks = {lv.price: lv.qty for lv in snap.asks}
        self.bid_floor = snap.bids[-1].price
        self.ask_ceiling = snap.asks[-1].price
        self.update_id = last_id
        self.state = BookState.LIVE
        self._buffer.clear()
        self.syncs += 1
        self.synced_at_ms = snap.local_ts_ms
        for ev in pending:
            if self.state is not BookState.LIVE:
                break
            self._apply(ev)
        return SnapshotResult.APPLIED

    def _apply(self, ev: DepthDiffEvent) -> None:
        assert self.update_id is not None
        if ev.final_update_id <= self.update_id:
            self.events_ignored += 1
            return
        if ev.first_update_id > self.update_id + 1:
            self.gaps_detected += 1
            log.warning(
                "depth sequence gap: local book discarded",
                extra={"book_id": self.update_id, "event_U": ev.first_update_id},
            )
            self._discard(BookState.DESYNCED)
            self._buffer = [ev]
            return
        for side, levels in ((self._bids, ev.bids), (self._asks, ev.asks)):
            for price, qty in levels:
                if qty == 0.0:
                    side.pop(price, None)
                else:
                    side[price] = qty
        self.update_id = ev.final_update_id
        self.events_applied += 1
        if self._bids and self._asks and max(self._bids) >= min(self._asks):
            self.corruptions_detected += 1
            log.warning("local book crossed after update: discarded")
            self._discard(BookState.DESYNCED)
            self._buffer = []

    # ---------------------------------------------------------------- views

    @_locked
    def view(self, max_levels: int | None = None) -> BookView | None:
        """Observed book restricted to the trusted range, or None if not LIVE."""
        if self.state is not BookState.LIVE or self.last_local_ms is None:
            return None
        bids = sorted((p for p in self._bids if p >= self.bid_floor), reverse=True)
        asks = sorted(p for p in self._asks if p <= self.ask_ceiling)
        if max_levels is not None:
            bids, asks = bids[:max_levels], asks[:max_levels]
        if not bids or not asks:
            return None
        local_ts = max(self.last_local_ms, self.synced_at_ms or 0)
        return BookView(
            symbol=self.symbol,
            source=BookSource.LOCAL_BOOK,
            local_ts_ms=local_ts,
            exchange_ts_ms=self.last_event_ms,
            update_id=self.update_id,
            bids=tuple(BookLevel(p, self._bids[p]) for p in bids),
            asks=tuple(BookLevel(p, self._asks[p]) for p in asks),
            bid_floor=self.bid_floor if max_levels is None else max(self.bid_floor, bids[-1]),
            ask_ceiling=self.ask_ceiling if max_levels is None else min(self.ask_ceiling, asks[-1]),
        )
