"""Parsers for Binance payloads (REST, WebSocket, bulk archives).

Every parser validates what it reads. Field meanings follow the official docs
(github.com/binance/binance-spot-api-docs, rest-api.md and web-socket-streams.md):

kline array: [open time, open, high, low, close, volume, close time, quote volume,
              number of trades, taker buy base volume, taker buy quote volume, ignore]
aggTrade:    a=id, p=price, q=qty, f/l=first/last trade id, T=time,
             m=buyer is maker (True => the TAKER was the SELLER), M=best match.

Timestamps: REST/WS return milliseconds by default. Spot archive files on
data.binance.vision use microseconds from 2025-01-01 onwards (verified on real files
from 2024-12 and 2026-12). ``to_ms`` normalises both, by magnitude.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cryptoquant.core.errors import DataValidationError
from cryptoquant.core.timeutils import Timeframe, is_candle_closed
from cryptoquant.core.types import Candle

_US_THRESHOLD = 10**15  # >= this is microseconds (ms would be year ~33658)
_MS_THRESHOLD = 10**12  # >= this is milliseconds (from 2001-09-09)


def to_ms(value: int | str | float) -> int:
    """Normalise a Binance epoch timestamp (ms or us) to integer milliseconds."""
    v = int(value)
    if v >= _US_THRESHOLD:
        return v // 1000
    if v >= _MS_THRESHOLD:
        return v
    raise DataValidationError(f"timestamp {value!r} is neither ms nor us epoch")


def _f(value: Any) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise DataValidationError(f"non-finite number {value!r}")
    return x


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("true", "1"):
        return True
    if s in ("false", "0"):
        return False
    raise DataValidationError(f"not a boolean: {value!r}")


def kline_close_time_anomaly(row: Sequence[Any], timeframe: Timeframe) -> str | None:
    """Describe a non-standard close time, or None if it is the documented open+tf-1.

    Klines are identified by their open time (official docs). Some legacy archive rows
    (e.g. 2017-09-06 12:00 UTC, 4h) carry close = open + tf, 1 ms off the convention.
    """
    open_ms, close_ms = to_ms(row[0]), to_ms(row[6])
    expected = open_ms + timeframe.ms - 1
    if close_ms == expected:
        return None
    return (
        f"close time {close_ms} != open + {timeframe} - 1 ({expected}), "
        f"off by {close_ms - expected} ms"
    )


def parse_kline_row(
    row: Sequence[Any],
    *,
    exchange: str,
    symbol: str,
    timeframe: Timeframe,
    close_time_tolerance_ms: int = 0,
) -> Candle:
    """Parse one kline array (REST or archive CSV row). Does NOT check closedness."""
    if len(row) < 11:
        raise DataValidationError(f"kline row has {len(row)} fields, expected 12")
    open_ms = to_ms(row[0])
    close_ms = to_ms(row[6])
    if abs(close_ms - (open_ms + timeframe.ms - 1)) > close_time_tolerance_ms:
        raise DataValidationError(
            f"close time {close_ms} inconsistent with open {open_ms} for {timeframe}"
        )
    return Candle(
        exchange=exchange,
        symbol=symbol,
        timeframe=timeframe,
        open_time_ms=open_ms,
        open=_f(row[1]),
        high=_f(row[2]),
        low=_f(row[3]),
        close=_f(row[4]),
        volume=_f(row[5]),
        quote_volume=_f(row[7]),
        trade_count=int(row[8]),
        taker_buy_base_volume=_f(row[9]),
        taker_buy_quote_volume=_f(row[10]),
    )


def is_outage_placeholder(row: Sequence[Any]) -> bool:
    """Zero-length, zero-volume, zero-trade kline: Binance's marker for an outage start.

    Real example (REST, 4h and 1h): open time 2017-09-06T16:00Z, close time == open time,
    volume 0, trades 0, O=H=L=C = previous close. It is not a candle; storing it would
    inject a fake flat price into indicators.
    """
    try:
        return to_ms(row[0]) == to_ms(row[6]) and float(row[5]) == 0 and int(row[8]) == 0
    except (ValueError, IndexError, DataValidationError):
        return False


def parse_closed_klines(
    rows: Sequence[Sequence[Any]],
    *,
    exchange: str,
    symbol: str,
    timeframe: Timeframe,
    now_ms: int,
    grace_ms: int,
    rejects: list[dict[str, Any]] | None = None,
) -> list[Candle]:
    """Parse REST klines and drop any candle that is not final at ``now_ms``.

    Binance returns the in-progress candle as the last element when the range reaches
    the present; it must never be stored as final. Outage placeholders and invalid rows
    raise, unless ``rejects`` is given: then they are appended there and skipped.
    """
    out: list[Candle] = []
    for row in rows:
        if is_outage_placeholder(row):
            if rejects is None:
                raise DataValidationError(f"outage placeholder kline {list(row)[:9]}")
            rejects.append({"issue": "outage_placeholder", "row": list(row)[:9]})
            continue
        try:
            c = parse_kline_row(row, exchange=exchange, symbol=symbol, timeframe=timeframe)
        except (DataValidationError, ValueError, IndexError) as exc:
            if rejects is None:
                raise
            rejects.append({"issue": "invalid_kline", "row": list(row)[:9], "reason": str(exc)})
            continue
        if is_candle_closed(c.open_time_ms, timeframe, now_ms, grace_ms):
            out.append(c)
    return out


def parse_ws_kline(
    payload: dict[str, Any], *, exchange: str, symbol: str
) -> tuple[Candle | None, bool]:
    """Parse a kline stream event. Returns (candle if closed else None, closed flag).

    The ``x`` flag is the exchange's statement that the kline is final; open klines
    are only used for monitoring, never stored.
    """
    k = payload["k"]
    tf = Timeframe(k["i"])
    closed = bool(k["x"])
    if not closed:
        return None, False
    row = [k["t"], k["o"], k["h"], k["l"], k["c"], k["v"], k["T"], k["q"], k["n"], k["V"], k["Q"]]
    return parse_kline_row(row, exchange=exchange, symbol=symbol, timeframe=tf), True


@dataclass(frozen=True, slots=True)
class AggTrade:
    agg_id: int
    price: float
    qty: float
    first_trade_id: int
    last_trade_id: int
    ts_ms: int
    buyer_is_maker: bool

    @property
    def taker_is_buyer(self) -> bool:
        return not self.buyer_is_maker

    def __post_init__(self) -> None:
        if not (self.price > 0 and self.qty > 0):
            raise DataValidationError(f"invalid aggTrade {self!r}")
        if self.last_trade_id < self.first_trade_id:
            raise DataValidationError(f"aggTrade trade-id range reversed {self!r}")


def parse_agg_trade(obj: dict[str, Any]) -> AggTrade:
    """REST or WS aggTrade object."""
    return AggTrade(
        agg_id=int(obj["a"]),
        price=_f(obj["p"]),
        qty=_f(obj["q"]),
        first_trade_id=int(obj["f"]),
        last_trade_id=int(obj["l"]),
        ts_ms=to_ms(obj["T"]),
        buyer_is_maker=_to_bool(obj["m"]),
    )


def parse_agg_trade_csv_row(row: Sequence[str]) -> AggTrade:
    """Archive CSV: id, price, qty, first id, last id, timestamp, buyer is maker, best match."""
    return AggTrade(
        agg_id=int(row[0]),
        price=_f(row[1]),
        qty=_f(row[2]),
        first_trade_id=int(row[3]),
        last_trade_id=int(row[4]),
        ts_ms=to_ms(row[5]),
        buyer_is_maker=_to_bool(row[6]),
    )


@dataclass(frozen=True, slots=True)
class BookLevel:
    price: float
    qty: float


@dataclass(frozen=True, slots=True)
class OrderBookSnapshot:
    """Top-of-book levels as observed at ``local_ts_ms`` (our receive time)."""

    symbol: str
    local_ts_ms: int
    last_update_id: int | None
    bids: tuple[BookLevel, ...]  # best (highest) first
    asks: tuple[BookLevel, ...]  # best (lowest) first

    def __post_init__(self) -> None:
        if not self.bids or not self.asks:
            raise DataValidationError("order book side empty")
        if any(a.price <= b.price for a, b in zip(self.bids, self.bids[1:], strict=False)):
            raise DataValidationError("bids not strictly descending")
        if any(b.price <= a.price for a, b in zip(self.asks, self.asks[1:], strict=False)):
            raise DataValidationError("asks not strictly ascending")
        if self.bids[0].price >= self.asks[0].price:
            raise DataValidationError("crossed or locked book")
        if any(lv.qty <= 0 for lv in (*self.bids, *self.asks)):
            raise DataValidationError("non-positive level quantity")

    @property
    def best_bid(self) -> float:
        return self.bids[0].price

    @property
    def best_ask(self) -> float:
        return self.asks[0].price

    @property
    def mid(self) -> float:
        return (self.best_bid + self.best_ask) / 2

    @property
    def spread_bps(self) -> float:
        return (self.best_ask - self.best_bid) / self.mid * 1e4

    def depth_quote_within(self, band_bps: float) -> tuple[float, float]:
        """Quote-currency depth per side within ``band_bps`` of mid (displayed only)."""
        lo = self.mid * (1 - band_bps / 1e4)
        hi = self.mid * (1 + band_bps / 1e4)
        bid = sum(lv.price * lv.qty for lv in self.bids if lv.price >= lo)
        ask = sum(lv.price * lv.qty for lv in self.asks if lv.price <= hi)
        return bid, ask

    def imbalance(self, levels: int) -> float:
        """(bid vol - ask vol) / (bid vol + ask vol) over the top ``levels`` levels."""
        b = sum(lv.qty for lv in self.bids[:levels])
        a = sum(lv.qty for lv in self.asks[:levels])
        return (b - a) / (b + a)


def parse_depth(obj: dict[str, Any], *, symbol: str, local_ts_ms: int) -> OrderBookSnapshot:
    """REST /depth response or WS partial-depth payload (same shape)."""

    def levels(raw: Sequence[Sequence[Any]]) -> tuple[BookLevel, ...]:
        return tuple(BookLevel(_f(p), _f(q)) for p, q, *_ in raw)

    return OrderBookSnapshot(
        symbol=symbol,
        local_ts_ms=local_ts_ms,
        last_update_id=int(obj["lastUpdateId"]) if "lastUpdateId" in obj else None,
        bids=levels(obj["bids"]),
        asks=levels(obj["asks"]),
    )


@dataclass(frozen=True, slots=True)
class BookTicker:
    symbol: str
    local_ts_ms: int
    update_id: int | None
    bid: float
    bid_qty: float
    ask: float
    ask_qty: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def spread_bps(self) -> float:
        return (self.ask - self.bid) / self.mid * 1e4


def parse_book_ticker(obj: dict[str, Any], *, symbol: str, local_ts_ms: int) -> BookTicker:
    """REST bookTicker (bidPrice/askPrice...) or WS bookTicker (b/B/a/A)."""
    if "bidPrice" in obj:
        bid, bq, ask, aq = obj["bidPrice"], obj["bidQty"], obj["askPrice"], obj["askQty"]
        uid = None
    else:
        bid, bq, ask, aq = obj["b"], obj["B"], obj["a"], obj["A"]
        uid = int(obj["u"]) if "u" in obj else None
    t = BookTicker(symbol, local_ts_ms, uid, _f(bid), _f(bq), _f(ask), _f(aq))
    if not (0 < t.bid < t.ask):
        raise DataValidationError(f"invalid book ticker {t!r}")
    return t


@dataclass(frozen=True, slots=True)
class MarketMetadata:
    """Symbol filters from /api/v3/exchangeInfo. ``None`` = filter absent."""

    symbol: str
    status: str
    tick_size: float | None
    step_size: float | None
    min_qty: float | None
    max_qty: float | None
    market_max_qty: float | None
    min_notional: float | None
    max_notional: float | None
    raw: dict[str, Any]

    @property
    def is_trading(self) -> bool:
        return self.status == "TRADING"


def parse_symbol_info(info: dict[str, Any]) -> MarketMetadata:
    filters = {f["filterType"]: f for f in info.get("filters", [])}

    def get(ftype: str, key: str) -> float | None:
        f = filters.get(ftype)
        if f is None or key not in f:
            return None
        v = _f(f[key])
        return v if v > 0 else None

    notional = "NOTIONAL" if "NOTIONAL" in filters else "MIN_NOTIONAL"
    return MarketMetadata(
        symbol=str(info["symbol"]),
        status=str(info.get("status", "UNKNOWN")),
        tick_size=get("PRICE_FILTER", "tickSize"),
        step_size=get("LOT_SIZE", "stepSize"),
        min_qty=get("LOT_SIZE", "minQty"),
        max_qty=get("LOT_SIZE", "maxQty"),
        market_max_qty=get("MARKET_LOT_SIZE", "maxQty"),
        min_notional=get(notional, "minNotional"),
        max_notional=get(notional, "maxNotional"),
        raw=info,
    )
