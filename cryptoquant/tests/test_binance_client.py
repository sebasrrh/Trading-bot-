from __future__ import annotations

import itertools

import ccxt
import pytest
from tests.fakes import FakeExchange

from cryptoquant.config import AppConfig
from cryptoquant.core.errors import CryptoQuantError
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.data.binance import PublicMarketDataClient

NOW = 1_796_083_200_000 + 7 * 60_000 + 5_000  # 7m05s into a 15m candle


def client(
    cfg: AppConfig, ex: FakeExchange, sleeps: list[float] | None = None
) -> PublicMarketDataClient:
    return PublicMarketDataClient(
        cfg, exchange=ex, sleep=(sleeps if sleeps is not None else []).append
    )


def test_refuses_credentials(cfg: AppConfig) -> None:
    ex = FakeExchange(NOW)
    ex.apiKey = "abc"
    with pytest.raises(CryptoQuantError):
        PublicMarketDataClient(cfg, exchange=ex)


def test_real_exchange_has_private_endpoints_disabled(cfg: AppConfig) -> None:
    ex = PublicMarketDataClient._build_exchange(cfg)  # no network involved
    assert ex.urls["api"]["public"] == "https://data-api.binance.vision/api/v3"
    assert ".invalid" in ex.urls["api"]["private"]
    assert not ex.apiKey and not ex.secret


def test_pagination_and_open_candle_dropped(cfg: AppConfig) -> None:
    ex = FakeExchange(NOW)
    c = client(cfg, ex)
    start = NOW - 2500 * Timeframe.M15.ms
    candles = c.fetch_closed_candles(Timeframe.M15, start, NOW, now_ms=NOW)
    opens = [x.open_time_ms for x in candles]
    assert len([k for k, _ in ex.calls if k == "klines"]) == 3  # 1000 + 1000 + rest
    assert opens == sorted(set(opens))
    assert opens[-1] + Timeframe.M15.ms <= NOW  # in-progress candle excluded
    assert all(b - a == Timeframe.M15.ms for a, b in itertools.pairwise(opens))


def test_transient_errors_retried(cfg: AppConfig) -> None:
    ex = FakeExchange(NOW)
    ex.fail_next = [ccxt.RequestTimeout("t")]
    sleeps: list[float] = []
    out = client(cfg, ex, sleeps).fetch_klines_raw(Timeframe.H1, limit=2)
    assert len(out) == 2 and len(sleeps) == 1


def test_weight_budget_pauses(cfg: AppConfig) -> None:
    ex = FakeExchange(NOW)
    ex.last_response_headers = {"X-MBX-USED-WEIGHT-1M": "5000"}  # > 60% of 6000
    sleeps: list[float] = []
    client(cfg, ex, sleeps).fetch_klines_raw(Timeframe.H1, limit=1)
    assert sleeps and 0 < sleeps[0] <= 61


def test_clock_sync(cfg: AppConfig) -> None:
    cs = client(cfg, FakeExchange(NOW)).clock_sync()
    assert cs.server_ms == NOW
    assert cs.round_trip_ms >= 0
