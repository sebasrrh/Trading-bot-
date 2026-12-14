from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from cryptoquant.core.timeutils import Timeframe
from cryptoquant.data.parsing import AggTrade, BookTicker, OrderBookSnapshot
from cryptoquant.data.retry import RetryPolicy
from cryptoquant.data.stream import (
    ClosedCandleEvent,
    MarketStream,
    OpenKlineEvent,
    ShutdownEvent,
    StreamEvent,
    build_stream_url,
    decode_message,
)

MSGS: dict[str, str] = json.loads(
    (Path(__file__).parent / "fixtures" / "ws_messages.json").read_text()
)
KW: dict[str, Any] = {"exchange": "binance", "symbol": "BTC/USDT", "local_ts_ms": 1}


def test_url() -> None:
    url = build_stream_url(
        "wss://data-stream.binance.vision", "BTCUSDT", (Timeframe.M1, Timeframe.H4), 20
    )
    assert url == (
        "wss://data-stream.binance.vision/stream?streams=btcusdt@kline_1m/"
        "btcusdt@kline_4h/btcusdt@aggTrade/btcusdt@bookTicker/btcusdt@depth20@100ms"
    )


def test_decode_real_messages() -> None:
    assert isinstance(decode_message(MSGS["btcusdt@kline_1m_closed"], **KW), ClosedCandleEvent)
    assert isinstance(decode_message(MSGS["btcusdt@kline_1m_open"], **KW), OpenKlineEvent)
    assert isinstance(decode_message(MSGS["btcusdt@aggTrade"], **KW), AggTrade)
    assert isinstance(decode_message(MSGS["btcusdt@bookTicker"], **KW), BookTicker)
    assert isinstance(decode_message(MSGS["btcusdt@depth5@100ms"], **KW), OrderBookSnapshot)
    shutdown = json.dumps(
        {"stream": "!serverShutdown", "data": {"e": "serverShutdown", "E": 1, "T": 2}}
    )
    assert decode_message(shutdown, **KW) == ShutdownEvent(2)


class FakeWS:
    def __init__(self, script: list[str | None]) -> None:
        self.script = script  # None = go silent (stale)

    async def __aenter__(self) -> FakeWS:
        return self

    async def __aexit__(self, *a: object) -> None:
        return None

    async def recv(self) -> str:
        if not self.script:
            await asyncio.sleep(3600)
        item = self.script.pop(0)
        if item is None:
            await asyncio.sleep(3600)
        return item  # type: ignore[return-value]


def test_reconnects_after_stale_and_shutdown_and_skips_invalid() -> None:
    shutdown = json.dumps({"stream": "!serverShutdown", "data": {"e": "serverShutdown", "T": 2}})
    scripts = [
        [MSGS["btcusdt@aggTrade"], "{not json", None],  # invalid, then silence
        [MSGS["btcusdt@kline_1m_closed"], shutdown],  # server shutdown
        [MSGS["btcusdt@bookTicker"]],  # then we stop
    ]
    events: list[StreamEvent] = []
    connects: list[int] = []
    stop = asyncio.Event()

    def connect(url: str, **kw: Any) -> FakeWS:
        return FakeWS(scripts.pop(0) if scripts else [None])

    async def on_event(ev: StreamEvent) -> None:
        events.append(ev)
        if isinstance(ev, BookTicker):
            stop.set()

    async def on_connect(n: int) -> None:
        connects.append(n)

    s = MarketStream(
        "wss://x",
        exchange="binance",
        symbol="BTC/USDT",
        on_event=on_event,
        on_connect=on_connect,
        stale_seconds=0.05,
        policy=RetryPolicy(10, 0.001, 0.001),
        connect=connect,
    )
    asyncio.run(asyncio.wait_for(s.run(stop), timeout=10))
    assert connects == [1, 2, 3]
    assert [type(e).__name__ for e in events] == ["AggTrade", "ClosedCandleEvent", "BookTicker"]
    assert s.invalid_messages == 1
