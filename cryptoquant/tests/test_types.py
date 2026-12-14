from __future__ import annotations

import pytest

from cryptoquant.core.errors import DataValidationError
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.core.types import Action, Candle

T0 = 1_767_607_200_000  # 2026-01-05T10:00Z, aligned to 4h


def make(**kw: object) -> Candle:
    base: dict[str, object] = dict(
        exchange="binance",
        symbol="BTC/USDT",
        timeframe=Timeframe.M15,
        open_time_ms=T0,
        open=100.0,
        high=110.0,
        low=95.0,
        close=105.0,
        volume=10.0,
        taker_buy_base_volume=4.0,
    )
    base.update(kw)
    return Candle(**base)  # type: ignore[arg-type]


def test_valid_candle() -> None:
    c = make()
    assert c.close_time_ms == T0 + Timeframe.M15.ms


@pytest.mark.parametrize(
    "kw",
    [
        {"high": 104.0},
        {"low": 101.0},
        {"open": -1.0},
        {"close": float("nan")},
        {"volume": -1.0},
        {"taker_buy_base_volume": 11.0},
        {"open_time_ms": T0 + 1},
    ],
)
def test_invalid_candles_rejected(kw: dict[str, object]) -> None:
    with pytest.raises(DataValidationError):
        make(**kw)


def test_no_short_action() -> None:
    assert {a.value for a in Action} == {"LONG", "NO_TRADE"}
