from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from cryptoquant.config import (
    AppConfig,
    IndicatorConfig,
    MeanReversionConfig,
    RegimeConfig,
    TrendStrategyConfig,
)
from cryptoquant.signals.base import (
    BLOCK_DATA_GAP,
    BLOCK_INSUFFICIENT_DATA,
    BLOCK_REGIME,
    mirror_regimes,
)
from cryptoquant.signals.strategies import MeanReversion, TrendMomentumOrderflow, build_strategies


def _trend(**params: Any) -> TrendMomentumOrderflow:
    return TrendMomentumOrderflow(TrendStrategyConfig(**params), IndicatorConfig(), RegimeConfig())


def _long_bar(**overrides: Any) -> dict[str, Any]:
    """A bar that satisfies every LONG condition of the trend strategy (breakout)."""
    row: dict[str, Any] = {
        "open_time_ms": 0,
        "regime": "strong_bullish",
        "h1_close": 105.0,
        "h1_ema_fast": 104.0,
        "h1_ema_slow": 100.0,
        "h1_vwap": 103.0,
        "h1_rsi": 60.0,
        "h1_macd_hist": 1.0,
        "open": 101.0,
        "high": 103.0,
        "low": 99.0,  # traded below VWAP within the window
        "close": 102.5,
        "vwap": 100.0,
        "rsi": 60.0,
        "macd_hist": 2.0,
        "relvol": 1.5,
        "taker_buy_ratio": 0.6,
        "flow_delta": 5.0,
        "breakout_up": 1.0,
        "breakout_down": 0.0,
        "ema_pullback": 95.0,
        "atr": 1.0,
        "gap_in_window": 0.0,
    }
    row.update(overrides)
    return row


def _frame(last: dict[str, Any]) -> pd.DataFrame:
    """Two bars: a neutral bar, then ``last`` (MACD 'rising' compares with bar 0)."""
    first = _long_bar(macd_hist=1.0, low=100.5)  # stays above VWAP
    return pd.DataFrame([first, last])


def test_all_conditions_true_gives_long() -> None:
    strat = _trend()
    sig = strat.evaluate(_frame(_long_bar()))
    assert bool(sig["long_signal"].iloc[1])
    assert sig["long_entry"].iloc[1] == "breakout"
    assert sig["long_blocked"].iloc[1] == ""
    assert not bool(sig["short_signal"].iloc[1])


@pytest.mark.parametrize(
    ("overrides", "failing"),
    [
        ({"h1_ema_fast": 99.0}, "h1_trend"),
        ({"h1_rsi": 45.0}, "h1_momentum"),
        ({"low": 100.5}, "vwap_recovery"),
        ({"close": 99.5, "high": 100.5}, "vwap_recovery"),
        ({"rsi": 75.0}, "rsi"),
        ({"macd_hist": 0.5}, "macd"),  # positive but falling
        ({"relvol": 1.0}, "relvol"),
        ({"taker_buy_ratio": 0.5}, "orderflow"),
        ({"flow_delta": -1.0}, "orderflow"),
        ({"breakout_up": 0.0}, "trigger"),
    ],
)
def test_each_condition_is_necessary(overrides: dict[str, Any], failing: str) -> None:
    strat = _trend()
    frame = _frame(_long_bar(**overrides))
    sig = strat.evaluate(frame)
    assert not bool(sig["long_signal"].iloc[1])
    explanation = strat.explain(frame, sig, 1)
    assert failing in explanation["contradicting"]
    assert "regime" in explanation["supporting"]


def test_pullback_entry() -> None:
    strat = _trend()
    bar = _long_bar(breakout_up=0.0, ema_pullback=99.2, low=99.0, open=100.0, close=102.5)
    sig = strat.evaluate(_frame(bar))
    assert bool(sig["long_signal"].iloc[1])
    assert sig["long_entry"].iloc[1] == "pullback"


def test_trigger_optional() -> None:
    sig = _trend(require_entry_trigger=False).evaluate(_frame(_long_bar(breakout_up=0.0)))
    assert bool(sig["long_signal"].iloc[1])


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"regime": "sideways"}, BLOCK_REGIME),
        ({"regime": "abnormal"}, BLOCK_REGIME),
        ({"regime": "unknown"}, BLOCK_REGIME),
        ({"gap_in_window": 1.0}, BLOCK_DATA_GAP),
        ({"taker_buy_ratio": float("nan")}, BLOCK_INSUFFICIENT_DATA),
        ({"h1_rsi": float("nan"), "gap_in_window": 1.0}, BLOCK_INSUFFICIENT_DATA),
    ],
)
def test_blocks(overrides: dict[str, Any], reason: str) -> None:
    sig = _trend().evaluate(_frame(_long_bar(**overrides)))
    assert not bool(sig["long_signal"].iloc[1])
    assert sig["long_blocked"].iloc[1] == reason


def test_short_is_mirror_and_research_only() -> None:
    bar = _long_bar(
        regime="strong_bearish",
        h1_close=95.0,
        h1_ema_fast=96.0,
        h1_ema_slow=100.0,
        h1_vwap=97.0,
        h1_rsi=40.0,
        h1_macd_hist=-1.0,
        open=99.0,
        high=101.0,
        low=97.0,
        close=97.5,
        rsi=40.0,
        macd_hist=-2.0,
        taker_buy_ratio=0.4,
        flow_delta=-5.0,
        breakout_up=0.0,
        breakout_down=1.0,
    )
    frame = pd.DataFrame([_long_bar(macd_hist=-1.0), bar])
    sig = _trend().evaluate(frame)
    assert bool(sig["short_signal"].iloc[1])
    assert not bool(sig["long_signal"].iloc[1])
    assert sig["long_blocked"].iloc[1] == BLOCK_REGIME


def test_mirror_regimes() -> None:
    assert mirror_regimes(("strong_bullish", "sideways")) == ("strong_bearish", "sideways")


def test_mean_reversion() -> None:
    strat = MeanReversion(MeanReversionConfig(), IndicatorConfig(), RegimeConfig())
    base = {
        "open_time_ms": 0,
        "regime": "sideways",
        "bb_pct_b": -0.1,
        "rsi": 25.0,
        "vwap_dev_atr": -2.0,
        "relvol": 1.3,
    }
    sig = strat.evaluate(
        pd.DataFrame([base, {**base, "rsi": 35.0}, {**base, "regime": "weak_bullish"}])
    )
    assert sig["long_signal"].tolist() == [True, False, False]
    assert sig["long_blocked"].tolist() == ["", "", BLOCK_REGIME]
    short = {**base, "bb_pct_b": 1.1, "rsi": 75.0, "vwap_dev_atr": 2.0}
    assert bool(strat.evaluate(pd.DataFrame([short]))["short_signal"].iloc[0])


def test_strategy_identity_is_reproducible() -> None:
    a, b = _trend(), _trend()
    assert a.config_hash == b.config_hash
    assert a.strategy_id.startswith("mtf_trend_momentum_orderflow@1#")
    assert _trend(rsi_min=55.0).config_hash != a.config_hash
    other_ind = TrendMomentumOrderflow(
        TrendStrategyConfig(), IndicatorConfig(ema_fast=40), RegimeConfig()
    )
    assert other_ind.config_hash != a.config_hash


def test_strategy_config_guards() -> None:
    for bad in (("sideways",), ("abnormal",), ("unknown",), ()):
        with pytest.raises(ValidationError):
            TrendStrategyConfig(allowed_regimes=bad)
    with pytest.raises(ValidationError):
        MeanReversionConfig(allowed_regimes=("abnormal",))
    with pytest.raises(ValidationError):
        TrendStrategyConfig(rsi_min=70.0, rsi_max=60.0)


def test_build_strategies_from_config(cfg: AppConfig) -> None:
    strategies = build_strategies(cfg)
    assert set(strategies) == {"mtf_trend_momentum_orderflow", "mean_reversion"}


def test_missing_columns_raise() -> None:
    with pytest.raises(ValueError):
        _trend().evaluate(pd.DataFrame([{"regime": "strong_bullish"}]))
