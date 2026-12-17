"""Shared event schema, 15-minute settlement clock and constants.

Every component (synthetic generator, recorded replay, live feed) speaks these
normalised events. Two clocks are carried on every event:

* ``ts``      – local arrival time in ns. This is the *ordering* clock: the state
                engine and the snapshot scheduler only ever see events in ``ts``
                order, and a snapshot at time t contains exactly the events with
                ``ts < t``. Using arrival time (not exchange time) is what makes
                backtests honest about latency.
* ``exch_ts`` – exchange event/trade time in ns. Used for settlement (which trade
                is the last one before the boundary) and clock-skew monitoring.
"""

from __future__ import annotations

import datetime as _dt
from typing import NamedTuple, Optional, Tuple, Union

NS_PER_S = 1_000_000_000
NS_PER_MS = 1_000_000
WINDOW_S = 900
WINDOW_NS = WINDOW_S * NS_PER_S
SECONDS_PER_YEAR = 365.25 * 86400.0
FUNDING_INTERVAL_S = 8 * 3600

SPOT = "spot"
PERP = "perp"

Level = Tuple[float, float]


class Trade(NamedTuple):
    ts: int
    exch_ts: int
    venue: str
    price: float
    qty: float
    #: Binance ``m`` flag. True => buyer was maker => seller-initiated trade.
    #: ``None`` when the venue gives no aggressor flag (Lee-Ready is used instead).
    buyer_is_maker: Optional[bool]
    #: number of underlying fills aggregated into this print (aggTrade l-f+1)
    count: int = 1


class BookSnapshot(NamedTuple):
    ts: int
    exch_ts: int
    venue: str
    bids: Tuple[Level, ...]
    asks: Tuple[Level, ...]
    #: REST ``lastUpdateId`` (diff-stream sync anchor); -1 for partial snapshots.
    last_update_id: int
    #: True => top-N partial book that fully replaces local state (no diff sync).
    is_partial: bool


class BookDelta(NamedTuple):
    ts: int
    exch_ts: int
    venue: str
    bids: Tuple[Level, ...]
    asks: Tuple[Level, ...]
    first_id: int  # U
    final_id: int  # u
    prev_final_id: int  # pu (futures) or -1 (spot)


class BBO(NamedTuple):
    ts: int
    exch_ts: int
    venue: str
    bid: float
    bid_qty: float
    ask: float
    ask_qty: float


class MarkFunding(NamedTuple):
    ts: int
    exch_ts: int
    venue: str
    mark: float
    index: float
    funding_rate: float  # per funding interval (8h), decimal


class OpenInterest(NamedTuple):
    ts: int
    exch_ts: int
    venue: str
    oi: float


class ImpliedVol(NamedTuple):
    """Optional external short-dated IV feed (e.g. Deribit). Annualised decimals."""

    ts: int
    exch_ts: int
    venue: str
    atm_iv: float
    rr25: float


class OfficialStrike(NamedTuple):
    """The exchange's own published strike for a window (Kalshi ``floor_strike``).
    Recorded and replayed like any feed message, so live == replay."""

    ts: int
    venue: str
    window_id: int
    strike: float


class Control(NamedTuple):
    """In-band control message (data loss, disconnect). Recorded, so replay
    reproduces the exact state transitions the live engine went through."""

    ts: int
    venue: str
    kind: str


Event = Union[Trade, BookSnapshot, BookDelta, BBO, MarkFunding, OpenInterest, ImpliedVol, OfficialStrike, Control]


def window_id(ts_ns: int) -> int:
    """15-minute window index; windows are [k*900s, (k+1)*900s) UTC epoch."""
    return ts_ns // WINDOW_NS


def window_start_ns(wid: int) -> int:
    return wid * WINDOW_NS


def window_end_ns(wid: int) -> int:
    return (wid + 1) * WINDOW_NS


def tau_seconds(ts_ns: int) -> float:
    """Remaining time to the next :00/:15/:30/:45 UTC boundary, in seconds."""
    return (window_end_ns(window_id(ts_ns)) - ts_ns) / NS_PER_S


def fmt_ts(ts_ns: int) -> str:
    return _dt.datetime.fromtimestamp(ts_ns / NS_PER_S, tz=_dt.timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S.%f"
    )[:-3]


def fmt_iso(ts_ns: int) -> str:
    """Epoch ns -> 'YYYY-MM-DDTHH:MM:SS.ffffffZ' (exchange wire format)."""
    sec, ns = divmod(int(ts_ns), NS_PER_S)
    return _dt.datetime.fromtimestamp(sec, tz=_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{ns // 1000:06d}Z"


def parse_utc(s: str) -> int:
    """ISO-8601 UTC string -> epoch ns."""
    d = _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if d.tzinfo is None:
        d = d.replace(tzinfo=_dt.timezone.utc)
    return int(round(d.timestamp() * NS_PER_S))
