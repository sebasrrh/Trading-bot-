"""A multi-exchange BTC/USD composite, closer to Kalshi's settlement index.

From Albers, Cucuringu, Howison & Shestopaloff (2022), "Fragmentation, price
formation and cross-impact in bitcoin markets" (Applied Mathematical Finance
28(5)): bitcoin trades on many venues at once, prices are formed jointly
across them, and each venue's price strays from the common one. Kalshi
settles on the CF Benchmarks BRTI, built from several of those venues, so a
single venue (Coinbase) is a noisy stand-in for it; that error is what lost
most of the first paper test.

This module polls the public tickers of other BRTI constituent venues
(Kraken, Bitstamp, Gemini; no key), takes the median of fresh mid prices
together with Coinbase's (robust to one stale or odd venue), keeps one sample
per second, and gives its 60-second averages, the same rule as Kalshi's
strike and result. The live paper layer uses it to move Coinbase-based
probabilities onto the index (see basis.py). Features and models do not
change. Every reply is recorded (stream ``cmp``) for later analysis.

The median of mids is a simplification: the BRTI is a volume-weighted
median of the venues' order books, with its own constituents and rules.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Callable, Dict, Optional, Tuple

NS_PER_S = 1_000_000_000

TICKERS: Dict[str, str] = {
    "kraken": "https://api.kraken.com/0/public/Ticker?pair=XBTUSD",
    "bitstamp": "https://www.bitstamp.net/api/v2/ticker/btcusd/",
    "gemini": "https://api.gemini.com/v1/pubticker/btcusd",
}


def parse_mid(venue: str, text: str) -> float:
    """Mid price from one venue's public ticker reply (NaN if unusable)."""
    d = json.loads(text)
    if venue == "kraken":
        if d.get("error"):
            return math.nan
        r = next(iter((d.get("result") or {}).values()), None)
        if not r:
            return math.nan
        bid, ask = float(r["b"][0]), float(r["a"][0])
    else:  # bitstamp, gemini
        bid, ask = float(d["bid"]), float(d["ask"])
    if not (bid > 0 and ask >= bid):
        return math.nan
    return 0.5 * (bid + ask)


def _median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


class CompositeIndex:
    AVG_S = 60

    def __init__(self, clock, recorder=None, fetch: Optional[Callable] = None, venues: Optional[Dict[str, str]] = None,
                 poll_s: float = 1.0, stale_s: float = 5.0, max_dev_bps: float = 100.0) -> None:
        self.clock, self.rec, self.fetch = clock, recorder, fetch
        self.venues = dict(venues or TICKERS)
        self.poll_s, self.stale_s, self.max_dev_bps = poll_s, stale_s, max_dev_bps
        self.quotes: Dict[str, Tuple[int, float]] = {}  # venue -> (ts, mid)
        self.errors: Dict[str, int] = {v: 0 for v in self.venues}
        self.last_error: Dict[str, str] = {}
        self.samples: Dict[int, Tuple[float, int]] = {}  # second -> (composite, venues used)

    def config(self) -> dict:
        return {"venues": sorted(self.venues), "rule": "median of fresh mids incl. Coinbase", "stale_s": self.stale_s,
                "max_dev_bps": self.max_dev_bps}

    # ---- polling ----------------------------------------------------------
    async def _one(self, venue: str, url: str) -> None:
        try:
            if self.fetch is None:
                from .live_feed import fetch_text

                text = await fetch_text(url, timeout=3.0)
            else:
                text = await self.fetch(url)
            now = self.clock.now_ns()
            if self.rec is not None:
                from .live_feed import RawMsg, next_seq

                self.rec.raw(RawMsg(now, "composite", "cmp", json.dumps({"venue": venue, "text": text}), next_seq()))
            mid = parse_mid(venue, text)
            if mid == mid:
                self.quotes[venue] = (now, mid)
            else:
                self.errors[venue] += 1
                self.last_error[venue] = "unusable ticker"
        except Exception as e:  # noqa: BLE001
            self.errors[venue] += 1
            self.last_error[venue] = f"{type(e).__name__}: {e}"[:160]

    async def run(self, stop: asyncio.Event) -> None:
        while not stop.is_set():
            await asyncio.gather(*(self._one(v, u) for v, u in self.venues.items()))
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.poll_s / max(getattr(self.clock, "speed", 1.0), 1.0))
            except asyncio.TimeoutError:
                pass

    # ---- values -----------------------------------------------------------
    def value(self, now: int, coinbase_mid: float) -> Tuple[float, int]:
        """(composite mid, number of other venues used) as of ``now``."""
        stale = self.stale_s * NS_PER_S
        mids = [m for ts, m in self.quotes.values() if now - ts <= stale]
        if coinbase_mid > 0:
            # a venue far from Coinbase is more likely a bad print than the index
            mids = [m for m in mids if abs(1e4 * math.log(m / coinbase_mid)) <= self.max_dev_bps]
            n = len(mids)
            mids.append(coinbase_mid)
        else:
            n = len(mids)
        if not mids:
            return math.nan, 0
        return _median(mids), n

    def tick(self, now: int, coinbase_mid: float) -> Tuple[float, int]:
        """Called once per scoring tick: stores the second's sample."""
        v = self.value(now, coinbase_mid)
        if v[0] == v[0]:
            self.samples[now // NS_PER_S] = v
            if len(self.samples) > 2600:
                for k in sorted(self.samples)[: len(self.samples) - 2400]:
                    del self.samples[k]
        return v

    def avg(self, end_s: int, min_n: int = 50, min_venues: int = 1) -> float:
        """60-second average of seconds end_s-59 .. end_s (NaN if too few
        samples, or if other venues were missing for most of them)."""
        v = [self.samples[m] for m in range(end_s - self.AVG_S + 1, end_s + 1) if m in self.samples]
        good = [c for c, n in v if n >= min_venues]
        if len(good) < min_n:
            return math.nan
        return sum(good) / len(good)

    def status(self, now: int) -> dict:
        stale = self.stale_s * NS_PER_S
        return {"venues": {v: {"fresh": v in self.quotes and now - self.quotes[v][0] <= stale,
                               "mid": self.quotes.get(v, (0, None))[1], "errors": self.errors.get(v, 0),
                               "last_error": self.last_error.get(v, "")} for v in self.venues}}


async def _check() -> None:
    from .live_feed import fetch_text

    c = CompositeIndex(None)
    for v, url in c.venues.items():
        try:
            mid = parse_mid(v, await fetch_text(url, timeout=5.0))
            print(f"  {v:9s} mid ${mid:,.2f}")
        except Exception as e:  # noqa: BLE001
            print(f"  {v:9s} FAILED: {type(e).__name__}: {e}"[:200])


if __name__ == "__main__":  # python -m btc15m.composite : can this machine reach the other venues?
    print("public BTC/USD tickers used for the composite:")
    asyncio.run(_check())
