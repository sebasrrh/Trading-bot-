from __future__ import annotations

from datetime import UTC, datetime

import pytest

from cryptoquant.core.timeutils import (
    Timeframe,
    dt_to_ms,
    expected_open_times,
    floor_to_timeframe,
    is_candle_closed,
    last_closed_open_time,
    ms_to_dt,
)

T_1000 = dt_to_ms(datetime(2026, 1, 5, 10, 0, tzinfo=UTC))


def test_naive_datetime_rejected() -> None:
    with pytest.raises(ValueError, match="naive"):
        dt_to_ms(datetime(2026, 1, 1))  # noqa: DTZ001


def test_roundtrip() -> None:
    assert ms_to_dt(T_1000) == datetime(2026, 1, 5, 10, 0, tzinfo=UTC)


def test_timeframe_ms() -> None:
    assert Timeframe.M15.ms == 900_000
    assert Timeframe.H4.ms == 14_400_000


def test_floor() -> None:
    assert floor_to_timeframe(T_1000 + 7 * 60_000 + 123, Timeframe.M15) == T_1000


def test_candle_closed_with_grace() -> None:
    close = T_1000 + Timeframe.M15.ms
    assert not is_candle_closed(T_1000, Timeframe.M15, close - 1)
    assert not is_candle_closed(T_1000, Timeframe.M15, close + 2_000, grace_ms=3_000)
    assert is_candle_closed(T_1000, Timeframe.M15, close + 3_000, grace_ms=3_000)


def test_last_closed_open_time_never_returns_open_candle() -> None:
    close = T_1000 + Timeframe.M15.ms  # 10:15
    # 10:15:02 with 3s grace: the 10:00 candle is not yet final.
    assert last_closed_open_time(close + 2_000, Timeframe.M15, 3_000) == T_1000 - Timeframe.M15.ms
    assert last_closed_open_time(close + 4_000, Timeframe.M15, 3_000) == T_1000
    # Exhaustive property over a range of instants.
    for now in range(T_1000, T_1000 + 2 * Timeframe.M15.ms, 7_919):
        ot = last_closed_open_time(now, Timeframe.M15, 3_000)
        assert is_candle_closed(ot, Timeframe.M15, now, 3_000)
        assert not is_candle_closed(ot + Timeframe.M15.ms, Timeframe.M15, now, 3_000)


def test_expected_open_times() -> None:
    times = list(expected_open_times(T_1000 + 1, T_1000 + Timeframe.H1.ms, Timeframe.M15))
    assert times[0] == T_1000 + Timeframe.M15.ms
    assert times[-1] == T_1000 + Timeframe.H1.ms
    assert len(times) == 4
