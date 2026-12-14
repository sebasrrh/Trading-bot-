"""Live checks against Binance public endpoints. Run with: pytest -m network"""

from __future__ import annotations

import asyncio
import os

import pytest
import websockets

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe, utc_now_ms
from cryptoquant.data.binance import PublicMarketDataClient
from cryptoquant.data.stream import build_stream_url, decode_message

pytestmark = pytest.mark.network


def test_rest_endpoints_live(cfg: AppConfig) -> None:
    c = PublicMarketDataClient(cfg)
    meta = c.fetch_market_metadata()
    assert meta.symbol == "BTCUSDT" and meta.min_notional and meta.step_size
    assert abs(c.clock_sync().offset_ms) < 5_000
    now = utc_now_ms()
    candles = c.fetch_closed_candles(Timeframe.M15, now - 20 * Timeframe.M15.ms, now)
    assert candles and candles[-1].close_time_ms <= now
    ob = c.fetch_order_book(20)
    assert ob.best_bid < ob.best_ask
    assert c.fetch_agg_trades(limit=10)
    fx, _ = c.fetch_fx_mid()
    assert fx > 1


def test_websocket_live(cfg: AppConfig) -> None:
    url = build_stream_url(cfg.data.ws_base_url, "BTCUSDT", (Timeframe.M1,), 5)

    async def go() -> set[str]:
        kinds: set[str] = set()
        kw = {"proxy": os.environ["HTTPS_PROXY"]} if os.environ.get("HTTPS_PROXY") else {}
        async with websockets.connect(url, **kw) as ws:
            for _ in range(200):
                ev = decode_message(
                    await ws.recv(), exchange="binance", symbol="BTC/USDT", local_ts_ms=utc_now_ms()
                )
                kinds.add(type(ev).__name__)
                if {"AggTrade", "BookTicker", "OrderBookSnapshot"} <= kinds:
                    break
        return kinds

    assert {"AggTrade", "BookTicker", "OrderBookSnapshot"} <= asyncio.run(go())
