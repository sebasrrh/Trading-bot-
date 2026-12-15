"""Per-timeframe indicator frames and look-ahead-free multi-timeframe alignment.

Timing model
------------
A bar that opens at ``t`` on timeframe ``tf`` is final, and therefore usable, only at
``available_at_ms = t + tf.ms``. A decision on the decision timeframe (15m) is taken at
the close of its bar. Each higher-timeframe row is joined to a decision bar only if its
``available_at_ms`` is <= the decision bar's ``available_at_ms`` (``merge_asof``
backward). So at the 12:00 close a decision sees the 11:00-12:00 1h bar but never the
12:00-13:00 one.

A joined row older than ``higher.ms - decision.ms`` means the higher timeframe is
missing bars; it is rejected (NaN) instead of silently reusing stale values.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
import pandas as pd

from cryptoquant.config import IndicatorConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.indicators import core as ind

CANDLE_COLUMNS = (
    "open_time_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "taker_buy_base_volume",
)


class CandleLike(Protocol):
    open_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    taker_buy_base_volume: float | None


def candles_to_frame(rows: Sequence[CandleLike]) -> pd.DataFrame:
    """Chronological candle frame. Raises on duplicates or disorder (never re-sorted
    silently: that would hide an upstream bug)."""
    data = {c: [getattr(r, c) for r in rows] for c in CANDLE_COLUMNS}
    df = pd.DataFrame(data, columns=list(CANDLE_COLUMNS))
    df["open_time_ms"] = df["open_time_ms"].astype("int64")
    df["taker_buy_base_volume"] = df["taker_buy_base_volume"].astype(float)
    t = df["open_time_ms"].to_numpy()
    if len(t) > 1 and not np.all(np.diff(t) > 0):
        raise ValueError("candles must be strictly increasing in open_time_ms")
    return df


def compute_indicators(df: pd.DataFrame, tf: Timeframe, cfg: IndicatorConfig) -> pd.DataFrame:
    """Return ``df`` plus all indicator columns for one timeframe."""
    out = df.copy()
    o, h, lo, c, v = out["open_time_ms"], out["high"], out["low"], out["close"], out["volume"]
    tbv = out["taker_buy_base_volume"]
    out["available_at_ms"] = o + tf.ms

    out["ema_fast"] = ind.ema(c, cfg.ema_fast)
    out["ema_slow"] = ind.ema(c, cfg.ema_slow)
    out["ema_pullback"] = ind.ema(c, cfg.ema_pullback)
    out["rsi"] = ind.rsi(c, cfg.rsi_period)
    out = out.join(ind.macd(c, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal))
    out["atr"] = ind.atr(h, lo, c, cfg.atr_period)
    out["atr_pct"] = out["atr"] / c
    out = out.join(ind.adx(h, lo, c, cfg.adx_period))
    out = out.join(ind.bollinger(c, cfg.bb_period, cfg.bb_std))
    out["vwap"] = ind.session_vwap(o, h, lo, c, v)
    out["vwap_dev_atr"] = (c - out["vwap"]) / out["atr"]
    out["relvol"] = ind.relative_volume(v, cfg.relvol_period)
    out["log_ret"] = ind.log_returns(c)
    out["ret_vol"] = ind.realized_volatility(c, cfg.return_vol_window)
    # Return z-score against volatility known BEFORE this bar.
    out["ret_z"] = out["log_ret"].abs() / out["ret_vol"].shift(1)
    out["tr_atr"] = ind.true_range(h, lo, c) / out["atr"].shift(1)
    out["ema_fast_slope_atr"] = (out["ema_fast"] - out["ema_fast"].shift(cfg.ema_slope_bars)) / out[
        "atr"
    ]
    out["taker_buy_ratio"] = ind.taker_buy_ratio(v, tbv, cfg.flow_window_bars)
    out["flow_delta"] = (
        ind.volume_delta(v, tbv)
        .rolling(cfg.flow_window_bars, min_periods=cfg.flow_window_bars)
        .sum()
    )
    out["breakout_up"] = ind.breakout_up(h, c, cfg.breakout_lookback)
    out["breakout_down"] = ind.breakout_down(lo, c, cfg.breakout_lookback)
    out = out.join(ind.pivot_structure(h, lo, cfg.pivot_k))
    out = out.join(ind.gap_flags(o, tf.ms, cfg.gap_lookback_bars))
    # Booleans as float (1.0/0.0, NaN = unknown) so they survive alignment unchanged.
    for col in ("breakout_up", "breakout_down", "gap_before", "gap_in_window"):
        out[col] = out[col].astype(float)
    return out


def align(
    decision: pd.DataFrame,
    decision_tf: Timeframe,
    higher: pd.DataFrame,
    higher_tf: Timeframe,
    *,
    columns: Sequence[str],
    prefix: str,
) -> pd.DataFrame:
    """Attach the latest *final* ``higher`` row to every decision bar.

    Both frames must carry ``available_at_ms``. Joined columns are prefixed; a
    ``<prefix>age_ms`` column records how old the joined row is.
    """
    if higher_tf.ms < decision_tf.ms:
        raise ValueError("higher timeframe must not be finer than the decision timeframe")
    right = higher[["available_at_ms", *columns]].rename(
        columns={c: f"{prefix}{c}" for c in columns}
    )
    right = right.rename(columns={"available_at_ms": f"{prefix}available_at_ms"})
    merged = pd.merge_asof(
        decision.sort_values("available_at_ms"),
        right,
        left_on="available_at_ms",
        right_on=f"{prefix}available_at_ms",
        direction="backward",
        allow_exact_matches=True,
    )
    age = merged["available_at_ms"] - merged[f"{prefix}available_at_ms"]
    merged[f"{prefix}age_ms"] = age
    stale = ~(age <= higher_tf.ms - decision_tf.ms)
    joined = [f"{prefix}{c}" for c in columns]
    merged.loc[stale, joined] = np.nan
    merged[f"{prefix}stale"] = stale
    return merged


H1_COLUMNS: tuple[str, ...] = (
    "close",
    "ema_fast",
    "ema_slow",
    "rsi",
    "macd_hist",
    "vwap",
    "relvol",
    "tr_atr",
    "gap_in_window",
)
H4_COLUMNS: tuple[str, ...] = (
    "close",
    "ema_fast",
    "ema_slow",
    "ema_fast_slope_atr",
    "adx",
    "plus_di",
    "minus_di",
    "atr",
    "atr_pct",
    "structure",
    "gap_in_window",
)


def build_decision_frame(
    candles: dict[Timeframe, pd.DataFrame],
    cfg: IndicatorConfig,
    decision_tf: Timeframe = Timeframe.M15,
    vol_percentile_window: int = 2190,
    vol_percentile_min_bars: int = 540,
) -> pd.DataFrame:
    """Multi-timeframe frame: one row per decision bar, 1h columns prefixed ``h1_``,
    4h columns prefixed ``h4_``."""
    for tf in (decision_tf, Timeframe.H1, Timeframe.H4):
        if tf not in candles:
            raise ValueError(f"missing candles for {tf.value}")
    dec = compute_indicators(candles[decision_tf], decision_tf, cfg)
    h1 = compute_indicators(candles[Timeframe.H1], Timeframe.H1, cfg)
    h4 = compute_indicators(candles[Timeframe.H4], Timeframe.H4, cfg)
    h4["atr_pct_pctile"] = ind.rolling_percentile(
        h4["atr_pct"], vol_percentile_window, vol_percentile_min_bars
    )
    frame = align(dec, decision_tf, h1, Timeframe.H1, columns=H1_COLUMNS, prefix="h1_")
    frame = align(
        frame,
        decision_tf,
        h4,
        Timeframe.H4,
        columns=(*H4_COLUMNS, "atr_pct_pctile"),
        prefix="h4_",
    )
    return frame.reset_index(drop=True)
