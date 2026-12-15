"""Snapshot metrics for storage and analysis (all from an observed book)."""

from __future__ import annotations

from typing import Any

from cryptoquant.microstructure.book import BookView
from cryptoquant.microstructure.impact import volume_weighted_spread_bps


def _imbalance(b: float, a: float) -> float | None:
    return (b - a) / (b + a) if b + a > 0 else None


def _concentration(levels: list[float]) -> dict[str, float | None]:
    """Top-level share and Herfindahl index of level notionals (1/n = evenly spread,
    1 = all liquidity on one level)."""
    total = sum(levels)
    if total <= 0:
        return {"top_level_share": None, "hhi": None, "levels": 0}
    return {
        "top_level_share": levels[0] / total,
        "hhi": sum((x / total) ** 2 for x in levels),
        "levels": len(levels),
    }


def book_metrics(
    view: BookView,
    *,
    bands_bps: tuple[float, ...],
    levels: tuple[int, ...],
    concentration_band_bps: float,
    vw_spread_notionals: tuple[float, ...] = (),
) -> dict[str, Any]:
    """Spread, depth, imbalance and concentration. Every band figure says whether the
    trusted book covered it (``complete``); if not, the depth is a lower bound."""
    mid = view.mid
    out: dict[str, Any] = {
        "basis": "observed",
        "source": view.source.value,
        "mid": mid,
        "microprice": view.microprice,
        "spread": view.spread,
        "spread_bps": view.spread_bps,
        "best_bid_qty": view.bids[0].qty,
        "best_ask_qty": view.asks[0].qty,
        "coverage_bps": [view.bid_coverage_bps, view.ask_coverage_bps],
        "levels": [len(view.bids), len(view.asks)],
    }
    bands = {}
    for band in bands_bps:
        bid, ask = view.depth_within(band)
        cb, ca = view.covers(band)
        bands[f"{band:g}"] = {
            "bid_quote": bid,
            "ask_quote": ask,
            "imbalance": _imbalance(bid, ask),
            "complete": [cb, ca],
        }
    out["depth_bands"] = bands
    by_levels = {}
    for n in levels:
        bid, ask = view.depth_levels(n)
        by_levels[str(n)] = {"bid_quote": bid, "ask_quote": ask, "imbalance": _imbalance(bid, ask)}
    out["depth_levels"] = by_levels
    lo = mid * (1 - concentration_band_bps / 1e4)
    hi = mid * (1 + concentration_band_bps / 1e4)
    out["concentration"] = {
        "band_bps": concentration_band_bps,
        "bid": _concentration([lv.price * lv.qty for lv in view.bids if lv.price >= lo]),
        "ask": _concentration([lv.price * lv.qty for lv in view.asks if lv.price <= hi]),
    }
    out["volume_weighted_spread_bps"] = {
        f"{n:g}": volume_weighted_spread_bps(view, n) for n in vw_spread_notionals
    }
    return out
