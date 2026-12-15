"""Strategy variants (ablations), random-entry eligibility and benchmark states.

Variants recombine the per-condition columns a strategy already produced, so an
ablation differs from the full strategy only by the conditions it drops. Data blocks
(missing inputs, exchange gaps) always apply. Dropping ``regime`` is research only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cryptoquant.signals.base import BLOCK_DATA_GAP, BLOCK_INSUFFICIENT_DATA

TREND = "mtf_trend_momentum_orderflow"
MEAN_REVERSION = "mean_reversion"

TREND_CONDITIONS = (
    "regime",
    "h1_trend",
    "h1_momentum",
    "vwap_recovery",
    "rsi",
    "macd",
    "relvol",
    "orderflow",
    "trigger",
)
MR_CONDITIONS = ("regime", "bollinger", "rsi", "vwap_deviation", "volume")


@dataclass(frozen=True)
class Variant:
    key: str
    description: str
    conditions: tuple[str, ...]
    research_only: bool = False


def _without(all_: tuple[str, ...], *drop: str) -> tuple[str, ...]:
    return tuple(c for c in all_ if c not in drop)


VARIANTS: dict[str, tuple[Variant, ...]] = {
    TREND: (
        Variant("T0", "full strategy", TREND_CONDITIONS),
        Variant("T1", "without order flow", _without(TREND_CONDITIONS, "orderflow")),
        Variant("T2", "without relative volume", _without(TREND_CONDITIONS, "relvol")),
        Variant(
            "T3", "without volume and order flow", _without(TREND_CONDITIONS, "relvol", "orderflow")
        ),
        Variant("T4", "without entry trigger", _without(TREND_CONDITIONS, "trigger")),
        Variant("T5", "regime + 1h trend only (simple baseline)", ("regime", "h1_trend")),
        Variant(
            "T0_any_regime",
            "full strategy without the regime filter",
            _without(TREND_CONDITIONS, "regime"),
            research_only=True,
        ),
    ),
    MEAN_REVERSION: (
        Variant("M0", "full strategy", MR_CONDITIONS),
        Variant("M1", "without volume", _without(MR_CONDITIONS, "volume")),
        Variant("M2", "without VWAP deviation", _without(MR_CONDITIONS, "vwap_deviation")),
        Variant("M3", "regime + RSI only (simple baseline)", ("regime", "rsi")),
        Variant("M4", "regime + Bollinger only (simple baseline)", ("regime", "bollinger")),
        Variant(
            "M0_any_regime",
            "full strategy without the regime filter",
            _without(MR_CONDITIONS, "regime"),
            research_only=True,
        ),
    ),
}


def data_blocked(signals: pd.DataFrame, side: str = "long") -> np.ndarray:
    b = signals[f"{side}_blocked"].to_numpy()
    return np.asarray((b == BLOCK_INSUFFICIENT_DATA) | (b == BLOCK_DATA_GAP), dtype=bool)


def condition_entries(
    signals: pd.DataFrame, conditions: Sequence[str], side: str = "long"
) -> np.ndarray:
    """AND of the named conditions, never on data-blocked bars."""
    if not conditions:
        raise ValueError("a variant needs at least one condition")
    out = np.ones(len(signals), dtype=bool)
    for c in conditions:
        out &= signals[f"{side}_{c}"].to_numpy(dtype=bool)
    return np.asarray(out & ~data_blocked(signals, side), dtype=bool)


def random_eligible(signals: pd.DataFrame, side: str = "long") -> np.ndarray:
    """Bars a random-entry null may pick: the strategy's regime allows it and data is
    not blocked. Same exits as the strategy are applied afterwards."""
    return condition_entries(signals, ("regime",), side)


BULLISH = ("strong_bullish", "weak_bullish")


def benchmark_states(frame: pd.DataFrame) -> dict[str, tuple[str, np.ndarray]]:
    """State masks (known at each bar close) for the state-based benchmarks."""
    fast = frame["h4_ema_fast"].to_numpy(dtype=float)
    slow = frame["h4_ema_slow"].to_numpy(dtype=float)
    ema = np.where(np.isfinite(fast) & np.isfinite(slow), fast > slow, False)
    regime = frame["regime"].isin(BULLISH).to_numpy()
    return {
        "buy_and_hold": ("buy at the period start, sell at the end", np.ones(len(frame), bool)),
        "ema_4h_crossover": ("long while 4h EMA-50 > EMA-200", ema),
        "regime_timing": ("long while the 4h regime is bullish", regime),
    }
