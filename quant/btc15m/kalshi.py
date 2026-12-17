"""Kalshi KXBTC15M ("BTC Up or Down - 15 min"): read-only market data for
paper trading. No API key, no orders: this module cannot trade.

Contract (Kalshi rules): YES pays $1 if the simple average of the 60 one-second
CF Benchmarks BRTI prints before the close is >= the same average before the
open. The engine's ``strike_rule='avg60'`` reproduces that definition on the
settlement venue (Coinbase by default) as a proxy for BRTI; the *official*
Kalshi result is what settles paper positions, and the agreement rate between
proxy and official outcomes is tracked.

Data (public REST, polled; the Kalshi WebSocket needs an API key):

* ``GET /markets?series_ticker=KXBTC15M&status=open``   discovery
* ``GET /markets/{ticker}/orderbook``                    YES / NO resting bids
* ``GET /markets/{ticker}``                              status + official result

Kalshi's book lists only bids on each side: the YES ask is 1 - best NO bid
(and its size is that NO bid's size).
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .core import NS_PER_S, window_end_ns, window_id
from .live_feed import FeedStats, RawMsg, fetch_text, next_seq, parse_iso_ns

DEFAULT_BASES = (
    "https://api.elections.kalshi.com/trade-api/v2",
    "https://external-api.kalshi.com/trade-api/v2",
)
SERIES = "KXBTC15M"
VENUE = "kalshi"


# --------------------------------------------------------------------------
# Parsing (tolerant: Kalshi has served both integer cents and "_dollars" strings)
# --------------------------------------------------------------------------


def _price(v) -> float:
    """Kalshi price -> probability in [0, 1]. Ints / '45' are cents; '0.4500' dollars."""
    if v is None or v == "":
        return math.nan
    if isinstance(v, str):
        x = float(v)
        return x if "." in v and x <= 1.0 else x / 100.0
    x = float(v)
    return x / 100.0 if (isinstance(v, int) or x > 1.0) else x


def _levels(book: dict, side: str) -> List[Tuple[float, float]]:
    for key in (f"{side}_dollars", side):
        rows = book.get(key)
        if rows:
            out = []
            for r in rows:
                p, q = r[0], r[1]
                out.append((_price(p) if key == side else float(p), float(q)))
            return out
    return []


def parse_orderbook(obj: dict) -> dict:
    """{'yes_bid','yes_bid_size','yes_ask','yes_ask_size','depth_yes','depth_no'}."""
    book = obj.get("orderbook_fp") or obj.get("orderbook") or {}
    yes, no = _levels(book, "yes"), _levels(book, "no")
    by = max(yes, key=lambda r: r[0]) if yes else (math.nan, 0.0)
    bn = max(no, key=lambda r: r[0]) if no else (math.nan, 0.0)
    return {
        "yes_bid": by[0], "yes_bid_size": by[1],
        "yes_ask": 1.0 - bn[0] if bn[0] == bn[0] else math.nan, "yes_ask_size": bn[1],
        "depth_yes": sum(q for _, q in yes), "depth_no": sum(q for _, q in no),
    }


@dataclass
class KalshiMarket:
    ticker: str
    open_ns: int
    close_ns: int
    status: str
    result: str  # '' | 'yes' | 'no'
    floor_strike: float
    window_id: int
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def is_15m_window(self) -> bool:
        return self.close_ns - self.open_ns == 900 * NS_PER_S and self.close_ns == window_end_ns(self.window_id)


def parse_market(m: dict) -> KalshiMarket:
    close_ns = parse_iso_ns(str(m.get("close_time") or m.get("expiration_time")).replace("+00:00", "Z"))
    open_ns = parse_iso_ns(str(m["open_time"]).replace("+00:00", "Z")) if m.get("open_time") else close_ns - 900 * NS_PER_S
    fs = m.get("floor_strike")
    return KalshiMarket(
        ticker=m["ticker"], open_ns=open_ns, close_ns=close_ns, status=str(m.get("status", "")),
        result=str(m.get("result") or "").lower(), floor_strike=float(fs) if fs not in (None, "") else math.nan,
        window_id=window_id(close_ns - 1), raw=m,
    )


def kalshi_fee(price: float, contracts: int, coef: float = 0.07) -> float:
    """Kalshi taker fee for one order, dollars: ceil(coef * C * P * (1-P)) to the cent."""
    if contracts <= 0:
        return 0.0
    return math.ceil(round(coef * contracts * price * (1.0 - price) * 100.0, 9)) / 100.0


# --------------------------------------------------------------------------
# Feed: discovery + order book polling + official results
# --------------------------------------------------------------------------


@dataclass
class KalshiConfig:
    bases: Tuple[str, ...] = DEFAULT_BASES
    series: str = SERIES
    poll_s: float = 1.0
    discover_s: float = 20.0
    result_poll_s: float = 20.0
    result_give_up_s: float = 6 * 3600.0
    stale_quote_s: float = 3.0


class KalshiQuotes:
    """Quote source for the live engine (``quote(snap, pred)``) and a poller
    (``run(stop)``). Every HTTP response is recorded raw (venue 'kalshi',
    stream 'kx'); the market state never sees them, so feature parity with
    replay is untouched."""

    name = "kalshi"

    def __init__(self, clock, recorder=None, cfg: KalshiConfig = KalshiConfig(),
                 fetch: Callable = fetch_text, on_result: Optional[Callable[[int, int, dict], None]] = None) -> None:
        self.clock, self.rec, self.cfg, self.fetch = clock, recorder, cfg, fetch
        self.on_result = on_result
        # engine sink for the official strike (a RawMsg the engine records and replays)
        self.emit: Optional[Callable[[RawMsg], None]] = None
        self.strike_sent: Dict[int, float] = {}
        self.markets: Dict[int, KalshiMarket] = {}  # window_id -> market
        self.book: Optional[dict] = None  # latest parsed book + ticker/window/recv_ns
        self.pending: Dict[int, KalshiMarket] = {}  # closed, awaiting official result
        self.results: Dict[int, int] = {}
        self.stats = FeedStats(VENUE)
        self.base = cfg.bases[0]
        self.last_request_ms = math.nan

    # ---- HTTP ------------------------------------------------------------
    async def _get(self, path: str, kind: str) -> dict:
        err: Optional[Exception] = None
        for base in (self.base,) + tuple(b for b in self.cfg.bases if b != self.base):
            t0 = time.perf_counter()
            try:
                text = await self.fetch(base + path, timeout=5.0)
            except Exception as e:  # noqa: BLE001 - try the next host
                err = e
                continue
            self.last_request_ms = (time.perf_counter() - t0) * 1e3
            self.base = base
            now = self.clock.now_ns()
            if self.rec is not None:
                self.rec.raw(RawMsg(now, VENUE, "kx", json.dumps({"kind": kind, "path": path, "body": text}), next_seq()))
            self.stats.msgs += 1
            self.stats.last_msg_ns = now
            if not self.stats.connected:
                self.stats.connects += 1
            self.stats.connected, self.stats.last_error = True, ""
            return json.loads(text)
        self.stats.errors += 1
        self.stats.connected = False
        self.stats.last_error = f"{type(err).__name__}: {err}"[:200]
        raise err  # type: ignore[misc]

    async def discover(self) -> None:
        j = await self._get(f"/markets?series_ticker={self.cfg.series}&status=open&limit=50", "markets")
        for m in j.get("markets") or []:
            try:
                km = parse_market(m)
            except (KeyError, ValueError):
                continue
            if km.is_15m_window:
                self.markets[km.window_id] = km
        for w in sorted(self.markets)[:-12]:
            if w not in self.pending:
                self.markets.pop(w, None)

    def _emit_strikes(self, now: int) -> None:
        """Hand the engine each active window's published strike (once per value)."""
        if self.emit is None:
            return
        for w, m in sorted(self.markets.items()):
            k = m.floor_strike
            if not (k == k and k > 0) or m.open_ns > now or now >= m.close_ns or self.strike_sent.get(w) == k:
                continue
            self.strike_sent[w] = k
            self.emit(RawMsg(now, VENUE, "kxs", json.dumps({"window_id": w, "ticker": m.ticker, "floor_strike": k}), next_seq()))
        for w in sorted(self.strike_sent)[:-12]:
            del self.strike_sent[w]

    async def poll_book(self, wid: int) -> None:
        m = self.markets.get(wid)
        if m is None:
            return
        j = await self._get(f"/markets/{m.ticker}/orderbook", "orderbook")
        b = parse_orderbook(j)
        b.update(ticker=m.ticker, window_id=wid, recv_ns=self.clock.now_ns(), floor_strike=m.floor_strike)
        self.book = b

    async def poll_result(self, m: KalshiMarket) -> Optional[int]:
        j = await self._get(f"/markets/{m.ticker}", "market")
        km = parse_market(j.get("market", j))
        self.markets[km.window_id] = km
        if km.result in ("yes", "no"):
            return 1 if km.result == "yes" else 0
        return None

    # ---- loop ------------------------------------------------------------
    async def run(self, stop: asyncio.Event) -> None:
        last_disc = last_res = -1e18
        while not stop.is_set():
            t = time.monotonic()
            now = self.clock.now_ns()
            wid = window_id(now)
            try:
                cur = self.markets.get(wid)
                # rediscover on a new window, and every poll until its strike is published
                if t - last_disc >= self.cfg.discover_s or cur is None or not (cur.floor_strike == cur.floor_strike):
                    last_disc = t
                    await self.discover()
                    self._emit_strikes(self.clock.now_ns())
                await self.poll_book(wid)
            except Exception:  # noqa: BLE001 - recorded in stats; keep polling
                pass
            # windows that closed: wait for the official outcome
            for w, m in list(self.markets.items()):
                if m.close_ns <= now and w not in self.results and w not in self.pending:
                    self.pending[w] = m
            if self.pending and t - last_res >= self.cfg.result_poll_s:
                last_res = t
                for w, m in list(self.pending.items()):
                    try:
                        y = await self.poll_result(m)
                    except Exception:  # noqa: BLE001
                        continue
                    if y is not None:
                        self.pending.pop(w)
                        self.results[w] = y
                        if self.on_result:
                            self.on_result(w, y, self.markets[w].raw)
                    elif now - m.close_ns > self.cfg.result_give_up_s * NS_PER_S:
                        self.pending.pop(w)
                        if self.on_result:
                            self.on_result(w, -1, m.raw)  # -1: no official result
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.cfg.poll_s)
            except asyncio.TimeoutError:
                pass

    # ---- quote interface --------------------------------------------------
    def current(self, wid: int, now: int) -> Optional[dict]:
        b = self.book
        if b is None or b["window_id"] != wid:
            return None
        if now - b["recv_ns"] > self.cfg.stale_quote_s * NS_PER_S:
            return None
        if not (b["yes_bid"] == b["yes_bid"] and b["yes_ask"] == b["yes_ask"] and 0 < b["yes_bid"] < b["yes_ask"] < 1):
            return None
        return b

    def quote(self, snap: dict, pred: dict):
        b = self.current(int(snap["window_id"]), int(snap["ts"]))
        return None if b is None else (b["yes_bid"], b["yes_ask"])

    def sizes(self, snap: dict) -> Tuple[float, float]:
        b = self.current(int(snap["window_id"]), int(snap["ts"]))
        return (b["yes_bid_size"], b["yes_ask_size"]) if b else (math.nan, math.nan)

    def status(self, now: int) -> dict:
        b = self.book or {}
        m = self.markets.get(window_id(now))
        return {
            "base": self.base, "ticker": m.ticker if m else None, "connected": self.stats.connected,
            "age_ms": (now - b["recv_ns"]) / 1e6 if b else None, "request_ms": self.last_request_ms,
            "yes_bid": b.get("yes_bid"), "yes_ask": b.get("yes_ask"), "yes_bid_size": b.get("yes_bid_size"),
            "yes_ask_size": b.get("yes_ask_size"), "floor_strike": m.floor_strike if m else None,
            "pending_results": len(self.pending), "errors": self.stats.errors, "last_error": self.stats.last_error,
        }


async def check_kalshi(bases: Tuple[str, ...] = DEFAULT_BASES) -> int:
    """--check-kalshi: find the live KXBTC15M market and print its book."""
    from .core import fmt_ts
    from .live_feed import Clock

    kq = KalshiQuotes(Clock(), None, KalshiConfig(bases=bases))
    print(f"Kalshi {SERIES} read-only check (no API key, no orders) ...", flush=True)
    try:
        await kq.discover()
    except Exception as e:  # noqa: BLE001
        print(f"FAILED: cannot reach Kalshi: {kq.stats.last_error or e}")
        return 1
    now = kq.clock.now_ns()
    wid = window_id(now)
    print(f"host          : {kq.base}  ({kq.last_request_ms:.0f} ms)")
    print(f"open markets  : {len(kq.markets)} 15-minute windows found")
    m = kq.markets.get(wid)
    if m is None:
        print(f"FAILED: no open {SERIES} market for the window ending {fmt_ts(window_end_ns(wid))} UTC")
        return 1
    await kq.poll_book(wid)
    b = kq.book
    print(f"market        : {m.ticker}  window {fmt_ts(m.open_ns)[11:16]}-{fmt_ts(m.close_ns)[11:16]} UTC  status={m.status}")
    if m.floor_strike == m.floor_strike:
        print(f"Kalshi strike : ${m.floor_strike:,.2f}")
    print(f"YES bid / ask : {b['yes_bid'] * 100:.1f}c x {b['yes_bid_size']:,.0f}  /  {b['yes_ask'] * 100:.1f}c x {b['yes_ask_size']:,.0f}"
          f"   ({kq.last_request_ms:.0f} ms)")
    tau = (m.close_ns - now) / NS_PER_S
    print(f"time to close : {tau:.0f} s")
    try:  # spot for comparison with the strike (Coinbase public REST)
        j = json.loads(await fetch_text("https://api.exchange.coinbase.com/products/BTC-USD/ticker", timeout=5.0))
        px = float(j["price"])
        extra = f"  ({(px / m.floor_strike - 1) * 1e4:+.1f} bps vs strike)" if m.floor_strike == m.floor_strike else ""
        print(f"Coinbase spot : ${px:,.2f}{extra}")
    except Exception as e:  # noqa: BLE001
        print(f"Coinbase spot : skipped ({type(e).__name__})")
    try:
        j = await kq._get(f"/markets?series_ticker={SERIES}&status=settled&limit=3", "markets")
        for s in (j.get("markets") or [])[:3]:
            sm = parse_market(s)
            print(f"settled       : {sm.ticker}  result={sm.result or '?'}")
    except Exception:  # noqa: BLE001
        pass
    return 0
