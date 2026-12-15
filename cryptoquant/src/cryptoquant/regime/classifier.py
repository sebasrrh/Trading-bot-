"""Rule-based market regime classifier.

Inputs come from the multi-timeframe decision frame (``h4_*``, ``h1_*`` and decision
bar columns). Precedence, first match wins:

1. ``unknown``          a required input is missing (warm-up, stale higher timeframe).
2. ``abnormal``         latest 1h true range > ``abnormal_tr_atr_mult`` x previous ATR,
                        or the decision bar's |log return| > ``abnormal_return_sigma``
                        x trailing sigma.
3. ``high_volatility``  4h ATR% at or above its trailing ``high_vol_percentile``.
4. bullish / bearish    4h close and EMA-fast both on the same side of EMA-slow and
                        ADX >= ``adx_trend_min``. ``strong`` additionally needs
                        ADX >= ``adx_strong_min``, the matching DI on top and a
                        confirming swing structure (HH/HL or LH/LL); else ``weak``.
5. ``sideways``         everything else (mixed alignment or ADX below the minimum).

Exchange data gaps are NOT a market condition: they are reported by the strategies as
the ``data_gap`` block instead of being folded into ``abnormal``.

The thresholds are textbook defaults, not fitted values. Every rule is causal because
every input is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cryptoquant.config import RegimeConfig
from cryptoquant.core.types import Regime

REQUIRED_COLUMNS: tuple[str, ...] = (
    "h4_close",
    "h4_ema_fast",
    "h4_ema_slow",
    "h4_adx",
    "h4_plus_di",
    "h4_minus_di",
    "h4_structure",
    "h4_atr_pct_pctile",
    "h1_tr_atr",
    "ret_z",
)


def classify(frame: pd.DataFrame, cfg: RegimeConfig) -> pd.Series:
    """Return one :class:`Regime` value (as string) per row of ``frame``."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing_cols:
        raise ValueError(f"decision frame lacks columns {missing_cols}")

    unknown = frame[list(REQUIRED_COLUMNS)].isna().any(axis=1)

    abnormal = (frame["h1_tr_atr"] > cfg.abnormal_tr_atr_mult) | (
        frame["ret_z"] > cfg.abnormal_return_sigma
    )
    high_vol = frame["h4_atr_pct_pctile"] >= cfg.high_vol_percentile

    close, fast, slow = frame["h4_close"], frame["h4_ema_fast"], frame["h4_ema_slow"]
    adx, pdi, mdi = frame["h4_adx"], frame["h4_plus_di"], frame["h4_minus_di"]
    structure = frame["h4_structure"]
    trending = adx >= cfg.adx_trend_min
    strong_adx = adx >= cfg.adx_strong_min

    bull = (close > slow) & (fast > slow) & trending
    bear = (close < slow) & (fast < slow) & trending
    strong_bull = bull & strong_adx & (pdi > mdi) & (structure == 1.0)
    strong_bear = bear & strong_adx & (mdi > pdi) & (structure == -1.0)

    conditions = [
        unknown.to_numpy(),
        abnormal.to_numpy(),
        high_vol.to_numpy(),
        strong_bull.to_numpy(),
        bull.to_numpy(),
        strong_bear.to_numpy(),
        bear.to_numpy(),
    ]
    choices = [
        Regime.UNKNOWN.value,
        Regime.ABNORMAL.value,
        Regime.HIGH_VOLATILITY.value,
        Regime.STRONG_BULLISH.value,
        Regime.WEAK_BULLISH.value,
        Regime.STRONG_BEARISH.value,
        Regime.WEAK_BEARISH.value,
    ]
    labels = np.select(conditions, choices, default=Regime.SIDEWAYS.value)
    return pd.Series(labels, index=frame.index, name="regime")
