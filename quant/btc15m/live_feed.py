"""Asynchronous exchange ingestion: Binance WebSockets, REST resync, normalisers,
and a simulated Binance-format exchange for offline end-to-end runs.

Producer/consumer contract
--------------------------
Producers do the minimum on the socket path: read a frame, stamp local arrival
time, assign a global sequence number, ``put_nowait`` a ``RawMsg`` (raw text, no
JSON parsing) onto the engine queue. Parsing, normalisation and state updates
happen in the consumer (live_scorer), so a burst of market data never delays
socket reads. If the queue is full the message is dropped, counted, and the
venue is flagged for an in-band ``Control('data_loss')`` that invalidates its
book and forces a REST resync — deterministic and recorded, so replay
reproduces it.

``normalize_raw`` is the single parser used live *and* when replaying recorder
files, so recorded data re-enters the state engine through the same code.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import math
import random
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, NamedTuple, Optional

from .core import (
    BBO,
    NS_PER_MS,
    NS_PER_S,
    PERP,
    SPOT,
    BookDelta,
    BookSnapshot,
    Control,
    MarkFunding,
    OpenInterest,
    Trade,
)


class RawMsg(NamedTuple):
    recv_ns: int
    venue: str
    stream: str  # 'ws' (combined-stream envelope) | 'depthSnapshot' | 'openInterest' | 'control'
    text: str
    seq: int


_SEQ = itertools.count(1)


def next_seq() -> int:
    return next(_SEQ)


# --------------------------------------------------------------------------
# Endpoints
# --------------------------------------------------------------------------


@dataclass
class BinanceEndpoints:
    symbol: str = "BTCUSDT"
    spot_ws: str = "wss://stream.binance.com:9443/stream?streams={s}@aggTrade/{s}@depth@100ms"
    perp_ws: str = "wss://fstream.binance.com/stream?streams={s}@aggTrade/{s}@bookTicker/{s}@markPrice@1s"
    spot_depth_rest: str = "https://api.binance.com/api/v3/depth?symbol={S}&limit=1000"
    perp_depth_rest: str = "https://fapi.binance.com/fapi/v1/depth?symbol={S}&limit=1000"
    perp_oi_rest: str = "https://fapi.binance.com/fapi/v1/openInterest?symbol={S}"

    def fmt(self, url: str) -> str:
        return url.format(s=self.symbol.lower(), S=self.symbol.upper())


# --------------------------------------------------------------------------
# Normalisation (shared live / replay)
# --------------------------------------------------------------------------


def _levels(rows) -> tuple:
    return tuple((float(p), float(q)) for p, q in rows)


def normalize_binance(venue: str, data: dict, recv_ns: int) -> List:
    e = data.get("e")
    if e == "aggTrade":
        return [Trade(recv_ns, int(data["T"]) * NS_PER_MS, venue, float(data["p"]), float(data["q"]), bool(data["m"]), int(data["l"]) - int(data["f"]) + 1)]
    if e == "depthUpdate":
        return [BookDelta(recv_ns, int(data.get("E", 0)) * NS_PER_MS, venue, _levels(data["b"]), _levels(data["a"]), int(data["U"]), int(data["u"]), int(data.get("pu", -1)))]
    if e == "markPriceUpdate":
        return [MarkFunding(recv_ns, int(data["E"]) * NS_PER_MS, venue, float(data["p"]), float(data["i"]), float(data["r"]) if data.get("r") not in (None, "") else math.nan)]
    if e == "bookTicker" or ("b" in data and "B" in data and "a" in data and "A" in data and "u" in data):
        ex = int(data.get("E") or data.get("T") or 0) * NS_PER_MS
        return [BBO(recv_ns, ex, venue, float(data["b"]), float(data["B"]), float(data["a"]), float(data["A"]))]
    return []


def normalize_raw(rec) -> List:
    """RawMsg (or a recorder dict-like with the same fields) -> events."""
    recv, venue, stream, text = rec.recv_ns, rec.venue, rec.stream, rec.text
    if stream == "ws":
        obj = json.loads(text)
        data = obj.get("data", obj)
        return normalize_binance(venue, data, recv)
    if stream == "depthSnapshot":
        d = json.loads(text)
        return [BookSnapshot(recv, int(d.get("E", 0)) * NS_PER_MS, venue, _levels(d["bids"]), _levels(d["asks"]), int(d["lastUpdateId"]), False)]
    if stream == "openInterest":
        d = json.loads(text)
        return [OpenInterest(recv, int(d.get("time", 0)) * NS_PER_MS, venue, float(d["openInterest"]))]
    if stream == "control":
        return [Control(recv, venue, json.loads(text)["kind"])]
    return []


# --------------------------------------------------------------------------
# Clocks
# --------------------------------------------------------------------------


class Clock:
    """Wall clock in epoch ns."""

    speed = 1.0

    def now_ns(self) -> int:
        return time.time_ns()

    async def sleep_until(self, ts_ns: int) -> None:
        d = (ts_ns - self.now_ns()) / NS_PER_S
        if d > 0:
            await asyncio.sleep(d)

    def wall_seconds(self, virtual_ns: int) -> float:
        return virtual_ns / NS_PER_S / self.speed


class SimClock(Clock):
    """Virtual time running ``speed`` x faster than wall time from ``start_ns``."""

    def __init__(self, start_ns: int, speed: float = 1.0) -> None:
        self.v0 = start_ns
        self.m0 = time.monotonic_ns()
        self.speed = float(speed)

    def now_ns(self) -> int:
        return self.v0 + int((time.monotonic_ns() - self.m0) * self.speed)

    async def sleep_until(self, ts_ns: int) -> None:
        d = (ts_ns - self.now_ns()) / NS_PER_S / self.speed
        if d > 0:
            await asyncio.sleep(d)


# --------------------------------------------------------------------------
# Producers
# --------------------------------------------------------------------------


@dataclass
class FeedStats:
    venue: str
    connects: int = 0
    reconnects: int = 0
    msgs: int = 0
    errors: int = 0
    stale_timeouts: int = 0
    connected: bool = False
    last_error: str = ""
    last_msg_ns: int = 0


Sink = Callable[[RawMsg], None]


def control_msg(clock: Clock, venue: str, kind: str) -> RawMsg:
    return RawMsg(clock.now_ns(), venue, "control", json.dumps({"kind": kind}), next_seq())


class BinanceWSProducer:
    """One combined-stream WebSocket with reconnect, backoff + full jitter,
    protocol pings, and a no-data watchdog. Binance also drops connections every
    24 h; that is just another reconnect."""

    def __init__(self, venue: str, url: str, sink: Sink, clock: Clock, stats: FeedStats,
                 stale_s: float = 10.0, backoff_base_s: float = 0.5, backoff_cap_s: float = 30.0) -> None:
        self.venue, self.url, self.sink, self.clock, self.stats = venue, url, sink, clock, stats
        self.stale_s = stale_s
        self.base, self.cap = backoff_base_s, backoff_cap_s

    async def run(self, stop: asyncio.Event) -> None:
        from websockets.asyncio.client import connect  # websockets >= 13

        attempt = 0
        while not stop.is_set():
            try:
                async with connect(self.url, ping_interval=20, ping_timeout=20, open_timeout=10,
                                   close_timeout=2, max_size=2**23, max_queue=4096) as ws:
                    self.stats.connects += 1
                    self.stats.connected = True
                    attempt = 0
                    while not stop.is_set():
                        try:
                            text = await asyncio.wait_for(ws.recv(), timeout=self.stale_s)
                        except asyncio.TimeoutError:
                            self.stats.stale_timeouts += 1
                            raise ConnectionError(f"no data for {self.stale_s}s")
                        now = self.clock.now_ns()
                        self.sink(RawMsg(now, self.venue, "ws", text if isinstance(text, str) else text.decode(), next_seq()))
                        self.stats.msgs += 1
                        self.stats.last_msg_ns = now
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - any failure => reconnect
                self.stats.errors += 1
                self.stats.last_error = f"{type(e).__name__}: {e}"[:200]
            finally:
                if self.stats.connected:
                    self.sink(control_msg(self.clock, self.venue, "disconnect"))
                self.stats.connected = False
            if stop.is_set():
                break
            attempt += 1
            self.stats.reconnects += 1
            delay = random.uniform(0, min(self.cap, self.base * 2**attempt))  # full jitter
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass


async def fetch_text(url: str, timeout: float = 5.0) -> str:
    """HTTP GET off the event loop (urllib honours HTTPS_PROXY)."""

    def _get() -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()

    return await asyncio.to_thread(_get)


class BinanceRest:
    def __init__(self, ep: BinanceEndpoints) -> None:
        self.ep = ep

    async def depth(self, venue: str) -> str:
        url = self.ep.spot_depth_rest if venue == SPOT else self.ep.perp_depth_rest
        return await fetch_text(self.ep.fmt(url))

    async def open_interest(self) -> str:
        return await fetch_text(self.ep.fmt(self.ep.perp_oi_rest))


# --------------------------------------------------------------------------
# Simulated Binance-format exchange
# --------------------------------------------------------------------------


class SimulatedExchange:
    """Replays a synthetic ``EventTape`` as Binance combined-stream JSON in
    (virtual) real time: spot ``aggTrade`` + diff ``depthUpdate`` (U/u ids, so the
    consumer must run the real snapshot+diff sync), perp ``aggTrade`` +
    ``bookTicker`` + ``markPriceUpdate``; REST depth / open-interest endpoints;
    optional random diff drops to exercise gap detection and resync."""

    def __init__(self, tape, clock: Clock, gap_prob: float = 0.0, seed: int = 1, symbol: str = "BTCUSDT") -> None:
        self.tape = tape
        self.clock = clock
        self.gap_prob = gap_prob
        self.rng = random.Random(seed)
        self.sym = symbol
        self.book_b: Dict[float, float] = {}
        self.book_a: Dict[float, float] = {}
        self.uid = 1_000_000
        self.oi = (0, math.nan)
        self.dropped = 0
        self.stats = {SPOT: FeedStats(SPOT), PERP: FeedStats(PERP)}
        self.done = False

    @staticmethod
    def _env(stream: str, data: dict) -> str:
        return json.dumps({"stream": stream, "data": data}, separators=(",", ":"))

    def _to_msgs(self, ev) -> List[tuple]:
        s = self.sym.lower()
        ms = ev.exch_ts // NS_PER_MS
        if isinstance(ev, Trade):
            self.uid_t = getattr(self, "uid_t", 0) + ev.count
            d = {"e": "aggTrade", "E": ms + 1, "s": self.sym, "a": self.uid_t, "p": repr(ev.price), "q": repr(ev.qty),
                 "f": self.uid_t - ev.count + 1, "l": self.uid_t, "T": ms, "m": bool(ev.buyer_is_maker), "M": True}
            return [(ev.venue, self._env(f"{s}@aggTrade", d))]
        if isinstance(ev, BookSnapshot):
            nb = dict(ev.bids)
            na = dict(ev.asks)
            db = [[repr(p), repr(q)] for p, q in nb.items() if self.book_b.get(p) != q] + [[repr(p), "0"] for p in self.book_b if p not in nb]
            da = [[repr(p), repr(q)] for p, q in na.items() if self.book_a.get(p) != q] + [[repr(p), "0"] for p in self.book_a if p not in na]
            self.book_b, self.book_a = nb, na
            U = self.uid + 1
            self.uid += 1 + len(db) + len(da)  # several ids per update, like Binance
            d = {"e": "depthUpdate", "E": ms, "s": self.sym, "U": U, "u": self.uid, "b": db, "a": da}
            if self.gap_prob > 0 and self.rng.random() < self.gap_prob:
                self.dropped += 1
                return []
            return [(SPOT, self._env(f"{s}@depth@100ms", d))]
        if isinstance(ev, BBO):
            d = {"e": "bookTicker", "u": self.uid, "E": ms, "T": ms, "s": self.sym, "b": repr(ev.bid), "B": repr(ev.bid_qty), "a": repr(ev.ask), "A": repr(ev.ask_qty)}
            return [(PERP, self._env(f"{s}@bookTicker", d))]
        if isinstance(ev, MarkFunding):
            d = {"e": "markPriceUpdate", "E": ms, "s": self.sym, "p": repr(ev.mark), "i": repr(ev.index), "P": repr(ev.mark), "r": repr(ev.funding_rate), "T": ms + 3600_000}
            return [(PERP, self._env(f"{s}@markPrice@1s", d))]
        if isinstance(ev, OpenInterest):
            self.oi = (ms, ev.oi)
        return []

    async def run(self, sink: Sink, stop: asyncio.Event) -> None:
        for st in self.stats.values():
            st.connects, st.connected = 1, True
        n = 0
        for ev in self.tape.iter_events():
            if stop.is_set():
                break
            if ev.ts > self.clock.now_ns():
                await self.clock.sleep_until(ev.ts)
            for venue, text in self._to_msgs(ev):
                now = self.clock.now_ns()
                sink(RawMsg(now, venue, "ws", text, next_seq()))
                st = self.stats[venue]
                st.msgs += 1
                st.last_msg_ns = now
            n += 1
            if n % 200 == 0:
                await asyncio.sleep(0)  # never starve the consumer
        self.done = True
        for st in self.stats.values():
            st.connected = False

    async def depth(self, venue: str) -> str:
        await asyncio.sleep(0.02 / max(self.clock.speed, 1.0))
        return json.dumps({
            "lastUpdateId": self.uid,
            "bids": [[repr(p), repr(q)] for p, q in sorted(self.book_b.items(), reverse=True)],
            "asks": [[repr(p), repr(q)] for p, q in sorted(self.book_a.items())],
        })

    async def open_interest(self) -> str:
        ms, oi = self.oi
        if not math.isfinite(oi):
            raise RuntimeError("no OI yet")
        return json.dumps({"openInterest": repr(oi), "symbol": self.sym, "time": ms})
