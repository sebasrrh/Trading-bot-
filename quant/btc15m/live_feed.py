"""Asynchronous exchange ingestion: exchange WebSockets (Coinbase, Bitstamp,
Binance), Robinhood Crypto REST quotes, REST resync, normalisers, and a
simulated exchange for offline end-to-end runs.

Feeds (``FEEDS``)
-----------------
* ``coinbase``  (default live) Coinbase Exchange public WebSocket, BTC-USD:
  ``matches`` (every trade) + ``level2_batch`` (full book snapshot on
  subscribe, then batched updates). No API key, no regional block.
* ``bitstamp``  Bitstamp public WebSocket, btcusd: ``live_trades`` + the
  top-100 ``order_book`` (a full snapshot each message). No API key.
* ``binance``   Binance spot + USDS-M perp (blocked with HTTP 451 in some
  regions, e.g. the US).
* ``robinhood`` Robinhood Crypto Trading API best bid/ask, polled (it has no
  public stream), signed with ``ROBINHOOD_API_KEY`` / ``ROBINHOOD_PRIVATE_KEY``.
  Quotes only: no trades, so no strike / settlement tracking.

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
    fmt_iso,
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
    OfficialStrike,
)


class RawMsg(NamedTuple):
    recv_ns: int
    venue: str
    #: 'ws' (Binance combined-stream envelope) | 'cb' (Coinbase) | 'bs' (Bitstamp)
    #: | 'rh' (Robinhood best_bid_ask JSON) | 'depthSnapshot' | 'openInterest' | 'control'
    stream: str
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


@dataclass
class FeedSpec:
    """What a feed is and how the engine must be configured to consume it."""

    name: str
    label: str  # shown in the dashboard header, e.g. "COINBASE BTC-USD"
    symbol: str
    venues: tuple  # venues the feed provides
    depth_mode: Optional[str]  # spot venue sync mode
    tob_source: str = "book"
    has_trades: bool = True
    ws_url: str = ""
    rest_ticker: str = ""  # public REST price, used by --check-live as a cross-check


FEEDS: Dict[str, FeedSpec] = {
    "coinbase": FeedSpec("coinbase", "COINBASE BTC-USD", "BTC-USD", (SPOT,), "stream",
                         ws_url="wss://ws-feed.exchange.coinbase.com",
                         rest_ticker="https://api.exchange.coinbase.com/products/BTC-USD/ticker"),
    "bitstamp": FeedSpec("bitstamp", "BITSTAMP BTC-USD", "btcusd", (SPOT,), "stream",
                         ws_url="wss://ws.bitstamp.net",
                         rest_ticker="https://www.bitstamp.net/api/v2/ticker/btcusd/"),
    "binance": FeedSpec("binance", "BINANCE BTCUSDT", "BTCUSDT", (SPOT, PERP), "spot",
                        ws_url="wss://stream.binance.com:9443",
                        rest_ticker="https://api.binance.com/api/v3/ticker/price?symbol=BTCUSDT"),
    "robinhood": FeedSpec("robinhood", "ROBINHOOD BTC-USD", "BTC-USD", (SPOT,), None, tob_source="bbo",
                          has_trades=False, ws_url="https://trading.robinhood.com"),
}


def coinbase_subscribe(product: str = "BTC-USD") -> List[str]:
    return [json.dumps({"type": "subscribe", "product_ids": [product], "channels": ["heartbeat", "matches", "level2_batch"]})]


def bitstamp_subscribe(pair: str = "btcusd") -> List[str]:
    return [json.dumps({"event": "bts:subscribe", "data": {"channel": f"{c}_{pair}"}}) for c in ("live_trades", "order_book")]


# --------------------------------------------------------------------------
# Normalisation (shared live / replay)
# --------------------------------------------------------------------------


def parse_iso_ns(s: str) -> int:
    """'2024-05-01T12:00:00.123456Z' -> epoch ns (exact to the microsecond)."""
    from datetime import datetime, timezone

    s = s.rstrip("Z")
    frac = 0
    if "." in s:
        s, f = s.split(".", 1)
        frac = int((f + "000000000")[:9])
    dt = datetime.strptime(s, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return int(dt.timestamp()) * NS_PER_S + frac


def normalize_coinbase(venue: str, d: dict, recv_ns: int) -> List:
    t = d.get("type")
    if t in ("match", "last_match"):
        # 'side' is the MAKER order's side: 'buy' => resting bid hit => taker sold
        return [Trade(recv_ns, parse_iso_ns(d["time"]), venue, float(d["price"]), float(d["size"]), d["side"] == "buy")]
    if t == "l2update":
        bids = tuple((float(p), float(q)) for side, p, q in d["changes"] if side == "buy")
        asks = tuple((float(p), float(q)) for side, p, q in d["changes"] if side != "buy")
        ex = parse_iso_ns(d["time"]) if d.get("time") else 0
        return [BookDelta(recv_ns, ex, venue, bids, asks, 0, 0, 0)]
    if t == "snapshot":
        return [BookSnapshot(recv_ns, 0, venue, _levels(d["bids"]), _levels(d["asks"]), 0, False)]
    return []  # subscriptions / heartbeat / error


def normalize_bitstamp(venue: str, msg: dict, recv_ns: int) -> List:
    ev, d = msg.get("event"), msg.get("data") or {}
    ch = msg.get("channel", "")
    if ev == "trade" and ch.startswith("live_trades"):
        # type 0 = buy (taker bought, maker was the seller), 1 = sell
        return [Trade(recv_ns, int(d["microtimestamp"]) * 1000, venue, float(d["price"]), float(d["amount"]), int(d["type"]) == 1)]
    if ev == "data" and ch.startswith("order_book"):
        return [BookSnapshot(recv_ns, int(d["microtimestamp"]) * 1000, venue, _levels(d["bids"]), _levels(d["asks"]), 0, False)]
    return []


def normalize_robinhood(venue: str, d: dict, recv_ns: int) -> List:
    out = []
    for r in d.get("results") or []:
        bid = float(r.get("bid_inclusive_of_sell_spread") or r["price"])
        ask = float(r.get("ask_inclusive_of_buy_spread") or r["price"])
        try:  # e.g. '2024-04-10T21:09:04.565073446-04:00'; any offset
            from datetime import datetime

            ts = str(r["timestamp"])
            head, _, frac = ts.partition(".")
            digits = "".join(itertools.takewhile(str.isdigit, frac))
            tz = frac[len(digits):] or "+00:00"
            ex = int(datetime.fromisoformat(head + tz.replace("Z", "+00:00")).timestamp()) * NS_PER_S + int((digits + "000000000")[:9])
        except (KeyError, ValueError):
            ex = 0
        out.append(BBO(recv_ns, ex, venue, bid, 1.0, ask, 1.0))  # sizes are not published
    return out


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
    if stream == "cb":
        return normalize_coinbase(venue, json.loads(text), recv)
    if stream == "bs":
        return normalize_bitstamp(venue, json.loads(text), recv)
    if stream == "rh":
        return normalize_robinhood(venue, json.loads(text), recv)
    if stream == "depthSnapshot":
        d = json.loads(text)
        return [BookSnapshot(recv, int(d.get("E", 0)) * NS_PER_MS, venue, _levels(d["bids"]), _levels(d["asks"]), int(d["lastUpdateId"]), False)]
    if stream == "openInterest":
        d = json.loads(text)
        return [OpenInterest(recv, int(d.get("time", 0)) * NS_PER_MS, venue, float(d["openInterest"]))]
    if stream == "control":
        return [Control(recv, venue, json.loads(text)["kind"])]
    if stream == "kxs":  # Kalshi's published strike for a window
        d = json.loads(text)
        return [OfficialStrike(recv, venue, int(d["window_id"]), float(d["floor_strike"]))]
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


_SSL_CTX = None


def ssl_context():
    """TLS context that verifies certificates (never disabled). Starts from the
    system store (which honours SSL_CERT_FILE) and adds certifi's CA bundle:
    the python.org installer for macOS ships with no root certificates, which
    otherwise fails every wss:// / https:// connect with
    CERTIFICATE_VERIFY_FAILED."""
    global _SSL_CTX
    if _SSL_CTX is None:
        import ssl

        ctx = ssl.create_default_context()
        try:
            import certifi

            ctx.load_verify_locations(cafile=certifi.where())
        except (ImportError, OSError):
            pass
        _SSL_CTX = ctx
    return _SSL_CTX


def describe_ws_error(e: Exception, url: str) -> str:
    """Readable reason for a failed connect, with the HTTP status if any."""
    status = getattr(getattr(e, "response", None), "status_code", None) or getattr(e, "status_code", None)
    msg = f"{type(e).__name__}: {e}"
    if "CERTIFICATE_VERIFY_FAILED" in msg:
        return ("TLS certificate check failed: this Python has no root certificates. "
                "Run: pip install -U certifi  (or, for python.org on macOS, open "
                "'/Applications/Python 3.x/Install Certificates.command'). " + msg)
    if status == 451 or "451" in msg:
        return ("HTTP 451: this exchange refuses connections from your region "
                "(Binance does this in the US). Use --feed coinbase or --feed bitstamp.")
    if status == 403:
        return f"HTTP 403 from {url}: blocked by a firewall, proxy or the exchange."
    return msg


class WSProducer:
    """One WebSocket with reconnect, backoff + full jitter, protocol pings, and
    a no-data watchdog. ``subscribe`` messages are sent after every connect;
    frames are forwarded raw, tagged with ``stream`` so ``normalize_raw`` knows
    the format. Exchanges also drop connections on their own (Binance every
    24 h, Bitstamp's ``bts:request_reconnect``); that is just a reconnect."""

    def __init__(self, venue: str, url: str, sink: Sink, clock: Clock, stats: FeedStats,
                 stale_s: float = 10.0, backoff_base_s: float = 0.5, backoff_cap_s: float = 30.0,
                 stream: str = "ws", subscribe: Optional[List[str]] = None) -> None:
        self.venue, self.url, self.sink, self.clock, self.stats = venue, url, sink, clock, stats
        self.stale_s = stale_s
        self.base, self.cap = backoff_base_s, backoff_cap_s
        self.stream = stream
        self.subscribe = list(subscribe or [])
        self.connected_at = 0.0
        self._kick = asyncio.Event()

    def request_reconnect(self) -> bool:
        """Ask for a fresh subscription (=> a fresh book snapshot). Ignored if
        the socket connected in the last 5 s (its snapshot is on its way)."""
        if self.stats.connected and time.monotonic() - self.connected_at > 5.0:
            self._kick.set()
            return True
        return False

    def _check_text(self, text: str) -> None:
        if self.stream == "cb" and text.startswith('{"type":"error"'):
            self.stats.last_error = ("coinbase: " + text)[:200]
        elif self.stream == "bs" and "bts:request_reconnect" in text:
            raise ConnectionError("bitstamp asked to reconnect")

    async def run(self, stop: asyncio.Event) -> None:
        from websockets.asyncio.client import connect  # websockets >= 13

        attempt = 0
        while not stop.is_set():
            try:
                tls = {"ssl": ssl_context()} if self.url.startswith("wss://") else {}
                async with connect(self.url, **tls, ping_interval=20, ping_timeout=20, open_timeout=10,
                                   close_timeout=2, max_size=2**25, max_queue=4096) as ws:
                    for m in self.subscribe:
                        await ws.send(m)
                    self.stats.connects += 1
                    self.stats.connected = True
                    self.stats.last_error = ""
                    self.connected_at = time.monotonic()
                    self._kick.clear()
                    attempt = 0
                    while not stop.is_set():
                        if self._kick.is_set():
                            raise ConnectionError("resubscribe for a fresh book snapshot")
                        try:
                            text = await asyncio.wait_for(ws.recv(), timeout=self.stale_s)
                        except asyncio.TimeoutError:
                            self.stats.stale_timeouts += 1
                            raise ConnectionError(f"no data for {self.stale_s}s")
                        now = self.clock.now_ns()
                        text = text if isinstance(text, str) else text.decode()
                        self._check_text(text)
                        self.sink(RawMsg(now, self.venue, self.stream, text, next_seq()))
                        self.stats.msgs += 1
                        self.stats.last_msg_ns = now
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001 - any failure => reconnect
                self.stats.errors += 1
                if not str(e).startswith("resubscribe"):
                    self.stats.last_error = describe_ws_error(e, self.url)[:200]
            finally:
                if self.stats.connected:
                    self.sink(control_msg(self.clock, self.venue, "disconnect"))
                self.stats.connected = False
            if stop.is_set():
                break
            attempt += 1
            self.stats.reconnects += 1
            delay = 0.0 if self._kick.is_set() else random.uniform(0, min(self.cap, self.base * 2**attempt))  # full jitter
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass


#: backwards-compatible name
BinanceWSProducer = WSProducer


async def fetch_text(url: str, timeout: float = 5.0, headers: Optional[dict] = None) -> str:
    """HTTP GET off the event loop (urllib honours HTTPS_PROXY)."""

    def _get() -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "btc15m-research/0.1", **(headers or {})})
        with urllib.request.urlopen(req, timeout=timeout, context=ssl_context() if url.startswith("https://") else None) as r:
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


class StreamBookRest:
    """'REST' side of feeds whose book snapshot arrives on the WebSocket
    (Coinbase, Bitstamp): a resync request re-subscribes instead of fetching.
    Returns None (nothing to enqueue). No perp => no open interest."""

    def __init__(self, producers: Dict[str, "WSProducer"]) -> None:
        self.producers = producers

    async def depth(self, venue: str) -> Optional[str]:
        p = self.producers.get(venue)
        if p is not None and p.stream == "cb":
            p.request_reconnect()  # Bitstamp: the next message is a full book anyway
        return None

    async def open_interest(self) -> str:
        raise RuntimeError("feed has no perpetual")


# --------------------------------------------------------------------------
# Robinhood Crypto Trading API (REST, signed; quotes only)
# --------------------------------------------------------------------------


class RobinhoodAuth:
    """Ed25519 request signing per the Robinhood Crypto Trading API:
    signature = sign(api_key + timestamp + path + method + body), base64.
    ``ROBINHOOD_PRIVATE_KEY`` is the base64 32-byte seed shown when the key is
    created. Needs ``pip install cryptography`` (or PyNaCl)."""

    def __init__(self, api_key: str, private_key_b64: str) -> None:
        import base64

        self.api_key = api_key
        seed = base64.b64decode(private_key_b64)[:32]
        try:
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

            k = Ed25519PrivateKey.from_private_bytes(seed)
            self._sign = k.sign
        except ImportError:
            try:
                from nacl.signing import SigningKey
            except ImportError as e:
                raise RuntimeError("--feed robinhood needs: pip install cryptography") from e
            k = SigningKey(seed)
            self._sign = lambda m: k.sign(m).signature

    @staticmethod
    def from_env() -> "RobinhoodAuth":
        import os

        key, pk = os.environ.get("ROBINHOOD_API_KEY"), os.environ.get("ROBINHOOD_PRIVATE_KEY")
        if not key or not pk:
            raise RuntimeError("--feed robinhood needs ROBINHOOD_API_KEY and ROBINHOOD_PRIVATE_KEY in the environment")
        return RobinhoodAuth(key, pk)

    def headers(self, path: str, method: str = "GET", body: str = "") -> dict:
        import base64

        ts = str(int(time.time()))
        sig = self._sign(f"{self.api_key}{ts}{path}{method}{body}".encode())
        return {"x-api-key": self.api_key, "x-timestamp": ts, "x-signature": base64.b64encode(sig).decode()}


class RobinhoodQuoteProducer:
    """Polls best bid/ask (Robinhood has no public market-data stream)."""

    base = "https://trading.robinhood.com"

    def __init__(self, venue: str, auth: RobinhoodAuth, sink: Sink, clock: Clock, stats: FeedStats,
                 symbol: str = "BTC-USD", poll_s: float = 1.0) -> None:
        self.venue, self.auth, self.sink, self.clock, self.stats = venue, auth, sink, clock, stats
        self.path = f"/api/v1/crypto/marketdata/best_bid_ask/?symbol={symbol}"
        self.poll_s = poll_s

    async def run(self, stop: asyncio.Event) -> None:
        fails = 0
        while not stop.is_set():
            try:
                text = await fetch_text(self.base + self.path, timeout=5.0, headers=self.auth.headers(self.path))
                now = self.clock.now_ns()
                if not self.stats.connected:
                    self.stats.connects += 1
                self.stats.connected, self.stats.last_error, fails = True, "", 0
                self.sink(RawMsg(now, self.venue, "rh", text, next_seq()))
                self.stats.msgs += 1
                self.stats.last_msg_ns = now
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                fails += 1
                self.stats.errors += 1
                self.stats.last_error = describe_ws_error(e, self.base)[:200]
                if self.stats.connected and fails >= 3:
                    self.stats.connected = False
                    self.sink(control_msg(self.clock, self.venue, "disconnect"))
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.poll_s * min(2**fails, 30))
            except asyncio.TimeoutError:
                pass


# --------------------------------------------------------------------------
# Simulated exchange (Binance or Coinbase message format)
# --------------------------------------------------------------------------


class SimulatedExchange:
    """Replays a synthetic ``EventTape`` as Binance combined-stream JSON in
    (virtual) real time: spot ``aggTrade`` + diff ``depthUpdate`` (U/u ids, so the
    consumer must run the real snapshot+diff sync), perp ``aggTrade`` +
    ``bookTicker`` + ``markPriceUpdate``; REST depth / open-interest endpoints;
    optional random diff drops to exercise gap detection and resync."""

    def __init__(self, tape, clock: Clock, gap_prob: float = 0.0, seed: int = 1, symbol: str = "BTCUSDT",
                 fmt: str = "binance") -> None:
        assert fmt in ("binance", "coinbase")
        self.fmt = fmt
        self.cb_need_snapshot = True
        self.cb_resubscribes = 0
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

    def _to_cb(self, ev) -> List[tuple]:
        """Coinbase Exchange format: 'match' + level2_batch 'snapshot'/'l2update'."""
        iso = fmt_iso(ev.exch_ts)
        if isinstance(ev, Trade) and ev.venue == SPOT:
            self.uid_t = getattr(self, "uid_t", 0) + 1
            d = {"type": "match", "trade_id": self.uid_t, "side": "buy" if ev.buyer_is_maker else "sell",
                 "size": repr(ev.qty), "price": repr(ev.price), "product_id": "BTC-USD", "time": iso}
            return [(SPOT, json.dumps(d, separators=(",", ":")))]
        if isinstance(ev, BookSnapshot):
            nb, na = dict(ev.bids), dict(ev.asks)
            if self.cb_need_snapshot:
                self.cb_need_snapshot = False
                self.book_b, self.book_a = nb, na
                d = {"type": "snapshot", "product_id": "BTC-USD",
                     "bids": [[repr(p), repr(q)] for p, q in sorted(nb.items(), reverse=True)],
                     "asks": [[repr(p), repr(q)] for p, q in sorted(na.items())]}
                return [(SPOT, json.dumps(d, separators=(",", ":")))]
            ch = [["buy", repr(p), repr(q)] for p, q in nb.items() if self.book_b.get(p) != q] + [["buy", repr(p), "0"] for p in self.book_b if p not in nb]
            ch += [["sell", repr(p), repr(q)] for p, q in na.items() if self.book_a.get(p) != q] + [["sell", repr(p), "0"] for p in self.book_a if p not in na]
            self.book_b, self.book_a = nb, na
            if not ch:
                return []
            return [(SPOT, json.dumps({"type": "l2update", "product_id": "BTC-USD", "changes": ch, "time": iso}, separators=(",", ":")))]
        return []  # no perp on Coinbase Exchange

    def _to_msgs(self, ev) -> List[tuple]:
        if self.fmt == "coinbase":
            return self._to_cb(ev)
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
            if self.fmt == "coinbase" and getattr(self, "_resub", False):
                # resync => the 'socket' drops and resubscribes: disconnect, then a snapshot
                self._resub = False
                self.cb_resubscribes += 1
                sink(control_msg(self.clock, SPOT, "disconnect"))
                self.cb_need_snapshot = True
            for venue, text in self._to_msgs(ev):
                now = self.clock.now_ns()
                sink(RawMsg(now, venue, "cb" if self.fmt == "coinbase" else "ws", text, next_seq()))
                st = self.stats[venue]
                st.msgs += 1
                st.last_msg_ns = now
            n += 1
            if n % 200 == 0:
                await asyncio.sleep(0)  # never starve the consumer
        self.done = True
        for st in self.stats.values():
            st.connected = False

    async def depth(self, venue: str) -> Optional[str]:
        if self.fmt == "coinbase":
            self._resub = True  # like StreamBookRest: re-subscribe for a snapshot
            return None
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
