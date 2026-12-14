"""UTC time handling.

Conventions used across the project:

* Internally every timestamp is an ``int`` of milliseconds since the Unix epoch, UTC.
* Naive ``datetime`` objects are rejected, never silently assumed to be UTC.
* A candle is identified by its open time. It covers ``[open, open + duration)``
  and is final only once ``now >= open + duration + grace``.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from enum import StrEnum


class Timeframe(StrEnum):
    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"

    @property
    def ms(self) -> int:
        return _TIMEFRAME_MS[self]

    @property
    def seconds(self) -> int:
        return self.ms // 1000


_TIMEFRAME_MS: dict[Timeframe, int] = {
    Timeframe.M1: 60_000,
    Timeframe.M5: 5 * 60_000,
    Timeframe.M15: 15 * 60_000,
    Timeframe.H1: 60 * 60_000,
    Timeframe.H4: 4 * 60 * 60_000,
}


def utc_now_ms() -> int:
    """Current wall-clock time in UTC milliseconds."""
    return time.time_ns() // 1_000_000


def dt_to_ms(dt: datetime) -> int:
    if dt.tzinfo is None or dt.tzinfo.utcoffset(dt) is None:
        raise ValueError("naive datetime rejected: attach a timezone (UTC) explicitly")
    return int(dt.timestamp() * 1000)


def ms_to_dt(ms: int) -> datetime:
    return datetime.fromtimestamp(ms / 1000, tz=UTC)


def floor_to_timeframe(ts_ms: int, tf: Timeframe) -> int:
    """Open time of the candle that contains ``ts_ms``."""
    return ts_ms - (ts_ms % tf.ms)


def is_aligned(ts_ms: int, tf: Timeframe) -> bool:
    return ts_ms % tf.ms == 0


def candle_close_ms(open_time_ms: int, tf: Timeframe) -> int:
    """Exclusive end of the candle (equals the next candle's open time)."""
    return open_time_ms + tf.ms


def is_candle_closed(open_time_ms: int, tf: Timeframe, now_ms: int, grace_ms: int = 0) -> bool:
    """True only when the candle can be treated as final."""
    return now_ms >= candle_close_ms(open_time_ms, tf) + grace_ms


def last_closed_open_time(now_ms: int, tf: Timeframe, grace_ms: int = 0) -> int:
    """Open time of the most recent candle that is final at ``now_ms``."""
    return floor_to_timeframe(now_ms - grace_ms, tf) - tf.ms


def expected_open_times(start_ms: int, end_ms: int, tf: Timeframe) -> range:
    """All aligned candle open times in ``[start_ms, end_ms]`` (for gap detection)."""
    first = floor_to_timeframe(start_ms, tf)
    if first < start_ms:
        first += tf.ms
    return range(first, end_ms + 1, tf.ms)
