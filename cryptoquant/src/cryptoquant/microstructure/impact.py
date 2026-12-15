"""Market impact by walking the observed book.

For a market order of a given quote notional the walk consumes levels from the touch
outward. Relative to the mid price, the execution cost splits into two parts that are
never counted twice:

    book_cost = (avg_fill - mid) / mid           (for a buy; mirrored for a sell)
              = half_spread + impact
    half_spread = (touch - mid) / mid             crossing the spread
    impact      = (avg_fill - touch) / mid        walking beyond the best level

The walk only uses levels inside the view's trusted range. If the order would need
levels beyond it, the result is ``complete=False``: the cost is unknown and the caller
must refuse the order, not extrapolate.

This is an estimate from displayed liquidity at one instant. It ignores hidden orders,
other traders reacting, and book changes during our latency; those are covered (as an
explicit assumption) by the latency allowance in :mod:`cryptoquant.microstructure.costs`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from cryptoquant.microstructure.book import BookView

Side = Literal["buy", "sell"]


@dataclass(frozen=True, slots=True)
class FillEstimate:
    side: Side
    requested_quote: float
    filled_quote: float
    filled_base: float
    avg_price: float | None
    worst_price: float | None
    levels_used: int
    complete: bool  # False: the trusted book could not absorb the order
    mid: float
    touch: float
    half_spread_bps: float
    impact_bps: float | None  # beyond the touch; None if incomplete
    book_cost_bps: float | None  # half_spread + impact; None if incomplete
    participation_of_level1: float  # requested / touch-level notional

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def walk_book(view: BookView, side: Side, quote_notional: float) -> FillEstimate:
    """Simulate a marketable order of ``quote_notional`` against ``view``.

    A buy consumes asks, a sell consumes bids. Quantities are not rounded to the
    exchange step size here; the execution engine does that before ordering.
    """
    if quote_notional <= 0:
        raise ValueError("quote_notional must be positive")
    levels = view.asks if side == "buy" else view.bids
    mid = view.mid
    touch = levels[0].price
    half_spread_bps = abs(touch - mid) / mid * 1e4
    remaining = quote_notional
    base = 0.0
    spent = 0.0
    used = 0
    worst: float | None = None
    for lv in levels:
        if remaining <= 1e-12:
            break
        level_quote = lv.price * lv.qty
        take = min(level_quote, remaining)
        base += take / lv.price
        spent += take
        remaining -= take
        used += 1
        worst = lv.price
    complete = remaining <= 1e-9 * quote_notional
    avg = spent / base if base > 0 else None
    if complete and avg is not None:
        sign = 1.0 if side == "buy" else -1.0
        impact = sign * (avg - touch) / mid * 1e4
        book_cost: float | None = half_spread_bps + impact
        impact_bps: float | None = impact
    else:
        impact_bps = None
        book_cost = None
    return FillEstimate(
        side=side,
        requested_quote=quote_notional,
        filled_quote=spent,
        filled_base=base,
        avg_price=avg,
        worst_price=worst,
        levels_used=used,
        complete=complete,
        mid=mid,
        touch=touch,
        half_spread_bps=half_spread_bps,
        impact_bps=impact_bps,
        book_cost_bps=book_cost,
        participation_of_level1=quote_notional / (levels[0].price * levels[0].qty),
    )


def volume_weighted_spread_bps(view: BookView, quote_notional: float) -> float | None:
    """(avg buy price - avg sell price) / mid for ``quote_notional`` on each side.

    Equals the round-trip book cost of trading that size now; None if the trusted book
    is too shallow on either side.
    """
    buy = walk_book(view, "buy", quote_notional)
    sell = walk_book(view, "sell", quote_notional)
    if not (buy.complete and sell.complete) or buy.avg_price is None or sell.avg_price is None:
        return None
    return (buy.avg_price - sell.avg_price) / view.mid * 1e4
