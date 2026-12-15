"""Independent cross-checks on stored data, and descriptive statistics for research notes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from cryptoquant.core.timeutils import Timeframe, floor_to_timeframe, ms_to_dt
from cryptoquant.db.models import TradeFlowBarRow
from cryptoquant.db.repository import load_candles


def flow_vs_kline(
    session: Session, symbol: str, start_ms: int, end_ms: int, tf: Timeframe = Timeframe.M15
) -> dict[str, Any]:
    """Compare 1m taker-flow bars (from trades) with candle taker-buy volume.

    Two independent Binance datasets must agree: the per-trade aggressor flag summed over
    a window, and the kline's own taker-buy field. Only windows whose 1m flow bars are all
    present and complete are compared.
    """
    flows = (
        session.execute(
            select(TradeFlowBarRow).where(
                TradeFlowBarRow.symbol == symbol,
                TradeFlowBarRow.interval == "1m",
                TradeFlowBarRow.bucket_start_ms.between(start_ms, end_ms + tf.ms),
            )
        )
        .scalars()
        .all()
    )
    by: dict[int, list[TradeFlowBarRow]] = {}
    for f in flows:
        by.setdefault(floor_to_timeframe(f.bucket_start_ms, tf), []).append(f)
    need = tf.ms // 60_000
    compared = 0
    max_rel_buy = max_rel_vol = 0.0
    count_mismatch = 0
    for c in load_candles(session, symbol, tf, start_ms, end_ms):
        parts = by.get(c.open_time_ms, [])
        if len(parts) != need or not all(p.complete for p in parts):
            continue
        compared += 1
        buy = sum(p.taker_buy_base for p in parts)
        vol = buy + sum(p.taker_sell_base for p in parts)
        n = sum(p.trade_count for p in parts)
        tb = c.taker_buy_base_volume or 0.0
        max_rel_buy = max(max_rel_buy, abs(buy - tb) / max(tb, 1e-12))
        max_rel_vol = max(max_rel_vol, abs(vol - c.volume) / max(c.volume, 1e-12))
        if c.trade_count is not None and n != c.trade_count:
            count_mismatch += 1
    return {
        "timeframe": tf.value,
        "windows_compared": compared,
        "max_rel_error_taker_buy": max_rel_buy,
        "max_rel_error_volume": max_rel_vol,
        "trade_count_mismatches": count_mismatch,
    }


def realized_volatility(
    session: Session, symbol: str, tf: Timeframe, start_ms: int, end_ms: int
) -> dict[str, Any]:
    """Descriptive volatility of close-to-close log returns over consecutive bars only."""
    rows = load_candles(session, symbol, tf, start_ms, end_ms)
    if len(rows) < 3:
        return {"timeframe": tf.value, "bars": len(rows)}
    t = np.array([r.open_time_ms for r in rows], dtype=np.int64)
    c = np.array([r.close for r in rows], dtype=float)
    consecutive = np.diff(t) == tf.ms  # never compute a return across a gap
    r = np.diff(np.log(c))[consecutive]
    absr = np.abs(r)
    bars_per_year = 365 * 86_400_000 / tf.ms
    sd = float(np.std(r, ddof=1))
    return {
        "timeframe": tf.value,
        "from": ms_to_dt(int(t[0])).isoformat(),
        "to": ms_to_dt(int(t[-1])).isoformat(),
        "returns": int(r.size),
        "std_bps": sd * 1e4,
        "mean_abs_bps": float(absr.mean()) * 1e4,
        "median_abs_bps": float(np.median(absr)) * 1e4,
        "p95_abs_bps": float(np.quantile(absr, 0.95)) * 1e4,
        "annualized_vol_pct": sd * math.sqrt(bars_per_year) * 100,
        "excess_kurtosis": float(((r - r.mean()) ** 4).mean() / r.var() ** 2 - 3),
    }
