"""Observed order-book views with explicit provenance and coverage.

A :class:`BookView` is what the liquidity gate reasons about. It always says:

* where it came from (``source``): a REST snapshot, the locally maintained book, or
  the top-N partial stream. All three are *observed* exchange data;
* when it was observed (``local_ts_ms``, and ``exchange_ts_ms`` when Binance sends one);
* how far from the mid price it is complete (``bid_floor`` / ``ask_ceiling``). Levels
  beyond those prices are unknown, not empty: depth measured over a wider band is only
  a lower bound, and an order that would walk past them cannot be priced.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from cryptoquant.core.errors import DataValidationError
from cryptoquant.data.parsing import BookLevel, OrderBookSnapshot


class BookSource(StrEnum):
    REST_SNAPSHOT = "rest_snapshot"
    LOCAL_BOOK = "local_book"
    PARTIAL_STREAM = "partial_stream"


@dataclass(frozen=True, slots=True)
class BookView:
    symbol: str
    source: BookSource
    local_ts_ms: int
    exchange_ts_ms: int | None
    update_id: int | None
    bids: tuple[BookLevel, ...]  # best first, all within the trusted range
    asks: tuple[BookLevel, ...]
    bid_floor: float  # bid levels >= this price are complete
    ask_ceiling: float  # ask levels <= this price are complete

    def __post_init__(self) -> None:
        if not self.bids or not self.asks:
            raise DataValidationError("book view side empty")
        if self.bids[0].price >= self.asks[0].price:
            raise DataValidationError("crossed or locked book")
        if any(a.price <= b.price for a, b in zip(self.bids, self.bids[1:], strict=False)):
            raise DataValidationError("bids not strictly descending")
        if any(b.price <= a.price for a, b in zip(self.asks, self.asks[1:], strict=False)):
            raise DataValidationError("asks not strictly ascending")
        if any(lv.qty <= 0 for lv in (*self.bids, *self.asks)):
            raise DataValidationError("non-positive level quantity")
        if self.bid_floor > self.bids[-1].price or self.ask_ceiling < self.asks[-1].price:
            raise DataValidationError("levels outside the trusted range")

    @classmethod
    def from_snapshot(
        cls,
        snap: OrderBookSnapshot,
        source: BookSource = BookSource.REST_SNAPSHOT,
        exchange_ts_ms: int | None = None,
    ) -> BookView:
        """A full snapshot of N levels is complete down to its last level per side."""
        return cls(
            symbol=snap.symbol,
            source=source,
            local_ts_ms=snap.local_ts_ms,
            exchange_ts_ms=exchange_ts_ms,
            update_id=snap.last_update_id,
            bids=snap.bids,
            asks=snap.asks,
            bid_floor=snap.bids[-1].price,
            ask_ceiling=snap.asks[-1].price,
        )

    # ------------------------------------------------------------------ prices

    @property
    def best_bid(self) -> float:
        return self.bids[0].price

    @property
    def best_ask(self) -> float:
        return self.asks[0].price

    @property
    def mid(self) -> float:
        return (self.best_bid + self.best_ask) / 2.0

    @property
    def spread(self) -> float:
        return self.best_ask - self.best_bid

    @property
    def spread_bps(self) -> float:
        return self.spread / self.mid * 1e4

    @property
    def microprice(self) -> float:
        """Top-of-book size-weighted price: leans toward the side with less size."""
        b, a = self.bids[0], self.asks[0]
        return (b.price * a.qty + a.price * b.qty) / (a.qty + b.qty)

    def age_ms(self, now_ms: int) -> int:
        return now_ms - self.local_ts_ms

    # ------------------------------------------------------------------ coverage

    @property
    def bid_coverage_bps(self) -> float:
        """How far below mid the bid side is known to be complete."""
        return (self.mid - self.bid_floor) / self.mid * 1e4

    @property
    def ask_coverage_bps(self) -> float:
        return (self.ask_ceiling - self.mid) / self.mid * 1e4

    def covers(self, band_bps: float) -> tuple[bool, bool]:
        return self.bid_coverage_bps >= band_bps, self.ask_coverage_bps >= band_bps

    # ------------------------------------------------------------------ depth

    def depth_within(self, band_bps: float) -> tuple[float, float]:
        """Quote depth per side within ``band_bps`` of mid. Where :meth:`covers` is False
        for a side the value is a LOWER BOUND."""
        lo = self.mid * (1 - band_bps / 1e4)
        hi = self.mid * (1 + band_bps / 1e4)
        bid = sum(lv.price * lv.qty for lv in self.bids if lv.price >= lo)
        ask = sum(lv.price * lv.qty for lv in self.asks if lv.price <= hi)
        return bid, ask

    def depth_levels(self, n: int) -> tuple[float, float]:
        """Quote depth of the top ``n`` levels per side (fewer if the view has fewer)."""
        return (
            sum(lv.price * lv.qty for lv in self.bids[:n]),
            sum(lv.price * lv.qty for lv in self.asks[:n]),
        )

    def truncated(self, levels: int) -> BookView:
        """Same view limited to ``levels`` per side (coverage shrinks accordingly)."""
        bids, asks = self.bids[:levels], self.asks[:levels]
        return BookView(
            self.symbol,
            self.source,
            self.local_ts_ms,
            self.exchange_ts_ms,
            self.update_id,
            bids,
            asks,
            max(self.bid_floor, bids[-1].price),
            min(self.ask_ceiling, asks[-1].price),
        )
