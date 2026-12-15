"""Real-time market data over Binance WebSocket (market-data-only endpoint).

Rules from the official docs (web-socket-streams.md):
  * base ``wss://data-stream.binance.vision`` (market data only), combined streams at
    ``/stream?streams=a/b/c``, events wrapped as {"stream": ..., "data": ...}
  * a connection lives at most 24h; ``serverShutdown`` announces a disconnect
  * server pings every 20s; a pong is required within a minute (``websockets`` answers
    pings automatically)
  * at most 5 incoming messages/s from us; we send none after connecting
  * at most 300 connection attempts per 5 minutes per IP: backoff keeps us far below

Only kline events with ``x == true`` become ``Candle`` objects. Payloads that fail
validation are counted and logged, never passed on.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import websockets

from cryptoquant.core.errors import DataValidationError
from cryptoquant.core.timeutils import Timeframe, utc_now_ms
from cryptoquant.core.types import Candle
from cryptoquant.data.parsing import (
    AggTrade,
    BookTicker,
    OrderBookSnapshot,
    parse_agg_trade,
    parse_book_ticker,
    parse_depth,
    parse_ws_kline,
)
from cryptoquant.data.retry import RetryPolicy

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ClosedCandleEvent:
    candle: Candle
    event_ms: int


@dataclass(frozen=True, slots=True)
class OpenKlineEvent:
    """In-progress kline: monitoring only, never stored."""

    timeframe: Timeframe
    open_time_ms: int
    event_ms: int


@dataclass(frozen=True, slots=True)
class ShutdownEvent:
    shutdown_at_ms: int


@dataclass(frozen=True, slots=True)
class DepthDiffEvent:
    """One ``<symbol>@depth@100ms`` event: absolute quantities for changed levels
    (quantity 0 = level removed), covering update ids ``first_update_id..final_update_id``."""

    first_update_id: int
    final_update_id: int
    event_ms: int
    local_ts_ms: int
    bids: tuple[tuple[float, float], ...]
    asks: tuple[tuple[float, float], ...]


def parse_depth_diff(data: dict[str, Any], *, local_ts_ms: int) -> DepthDiffEvent:
    def levels(raw: list[list[str]]) -> tuple[tuple[float, float], ...]:
        out = []
        for p, q, *_ in raw:
            price, qty = float(p), float(q)
            if not (price > 0 and qty >= 0):
                raise DataValidationError(f"invalid depth level {p}/{q}")
            out.append((price, qty))
        return tuple(out)

    first, final = int(data["U"]), int(data["u"])
    if first > final:
        raise DataValidationError(f"depth update ids reversed: U={first} u={final}")
    return DepthDiffEvent(
        first, final, int(data["E"]), local_ts_ms, levels(data["b"]), levels(data["a"])
    )


StreamEvent = (
    ClosedCandleEvent
    | OpenKlineEvent
    | BookTicker
    | OrderBookSnapshot
    | DepthDiffEvent
    | AggTrade
    | ShutdownEvent
)


def build_stream_url(
    base: str,
    symbol_id: str,
    timeframes: tuple[Timeframe, ...],
    depth_levels: int,
    *,
    diff_depth: bool = False,
) -> str:
    """Combined stream URL. ``diff_depth`` subscribes to the diff stream used to keep a
    full local book; otherwise the top-``depth_levels`` partial book stream."""
    s = symbol_id.lower()
    streams = [f"{s}@kline_{tf.value}" for tf in timeframes]
    depth = f"{s}@depth@100ms" if diff_depth else f"{s}@depth{depth_levels}@100ms"
    streams += [f"{s}@aggTrade", f"{s}@bookTicker", depth]
    return f"{base.rstrip('/')}/stream?streams={'/'.join(streams)}"


def decode_message(
    raw: str | bytes, *, exchange: str, symbol: str, local_ts_ms: int
) -> StreamEvent | None:
    """Turn one combined-stream message into a typed event (pure function)."""
    msg = json.loads(raw)
    stream = str(msg.get("stream", ""))
    data = msg.get("data", msg)
    if data.get("e") == "serverShutdown" or stream.endswith("serverShutdown"):
        return ShutdownEvent(int(data.get("T", local_ts_ms)))
    if "@kline_" in stream or data.get("e") == "kline":
        candle, closed = parse_ws_kline(data, exchange=exchange, symbol=symbol)
        if closed and candle is not None:
            return ClosedCandleEvent(candle, int(data["E"]))
        return OpenKlineEvent(Timeframe(data["k"]["i"]), int(data["k"]["t"]), int(data["E"]))
    if stream.endswith("@aggTrade") or data.get("e") == "aggTrade":
        return parse_agg_trade(data)
    if stream.endswith("@bookTicker"):
        return parse_book_ticker(data, symbol=symbol, local_ts_ms=local_ts_ms)
    if data.get("e") == "depthUpdate":
        return parse_depth_diff(data, local_ts_ms=local_ts_ms)
    if "@depth" in stream:
        return parse_depth(data, symbol=symbol, local_ts_ms=local_ts_ms)
    return None


Connector = Callable[..., Any]


class MarketStream:
    """Resilient consumer of one combined stream."""

    def __init__(
        self,
        url: str,
        *,
        exchange: str,
        symbol: str,
        on_event: Callable[[StreamEvent], Awaitable[None]],
        on_connect: Callable[[int], Awaitable[None]] | None = None,
        stale_seconds: float = 30.0,
        max_connection_seconds: float = 23 * 3600,
        policy: RetryPolicy | None = None,
        connect: Connector | None = None,
        rng: random.Random | None = None,
    ) -> None:
        self.url = url
        self._exchange = exchange
        self._symbol = symbol
        self._on_event = on_event
        self._on_connect = on_connect
        self._stale = stale_seconds
        self._max_conn = max_connection_seconds
        self._policy = policy or RetryPolicy(max_retries=10_000, base_seconds=1, max_seconds=60)
        self._connect = connect or websockets.connect
        self._rng = rng or random.Random()
        self.connections = 0
        self.messages = 0
        self.invalid_messages = 0
        self.last_message_local_ms: int | None = None
        self.connected = False

    def _connect_kwargs(self) -> dict[str, Any]:
        kw: dict[str, Any] = {"ping_interval": None, "max_queue": 4096, "open_timeout": 20}
        proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
        if proxy and self._connect is websockets.connect:
            kw["proxy"] = proxy
        return kw

    async def run(self, stop: asyncio.Event) -> None:
        attempt = 0
        while not stop.is_set():
            started = time.monotonic()
            try:
                async with self._connect(self.url, **self._connect_kwargs()) as ws:
                    self.connections += 1
                    self.connected = True
                    log.info("stream connected", extra={"connections": self.connections})
                    try:
                        if self._on_connect is not None:
                            await self._on_connect(self.connections)
                        reason = await self._consume(ws, stop, started)
                    finally:
                        self.connected = False
                    log.info("stream closing", extra={"reason": reason})
                    if reason in ("max_age", "server_shutdown"):
                        attempt = 0
                        continue
            except (OSError, asyncio.TimeoutError, websockets.WebSocketException) as exc:
                log.warning("stream error", extra={"error": f"{type(exc).__name__}: {exc}"})
            if stop.is_set():
                break
            # A connection that stayed healthy for a while resets the backoff.
            if time.monotonic() - started > 300:
                attempt = 0
            wait = self._policy.backoff(attempt, self._rng) + 0.5
            attempt += 1
            log.info("stream reconnecting", extra={"wait_s": round(wait, 2), "attempt": attempt})
            try:
                await asyncio.wait_for(stop.wait(), timeout=wait)
            except TimeoutError:
                pass

    async def _consume(self, ws: Any, stop: asyncio.Event, started: float) -> str:
        while not stop.is_set():
            if time.monotonic() - started > self._max_conn:
                return "max_age"
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=self._stale)
            except TimeoutError:
                log.warning("stream stale", extra={"silent_s": self._stale})
                return "stale"
            now = utc_now_ms()
            self.messages += 1
            self.last_message_local_ms = now
            try:
                ev = decode_message(
                    raw, exchange=self._exchange, symbol=self._symbol, local_ts_ms=now
                )
            except (DataValidationError, KeyError, ValueError, TypeError) as exc:
                self.invalid_messages += 1
                log.warning("invalid stream message", extra={"error": str(exc)[:200]})
                continue
            if ev is None:
                continue
            if isinstance(ev, ShutdownEvent):
                return "server_shutdown"
            await self._on_event(ev)
        return "stopped"
