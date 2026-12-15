"""The two research strategies. They are evaluated and reported separately, never
blended (spec: "Do not combine mean-reversion and trend-following signals
indiscriminately").

These are hypotheses. Nothing here has been shown to have positive expectancy; that is
the job of the Phase 5 backtester on out-of-sample data, net of costs.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd

from cryptoquant.config import (
    AppConfig,
    MeanReversionConfig,
    TrendStrategyConfig,
)
from cryptoquant.signals.base import Condition, Strategy, mirror_regimes


class TrendMomentumOrderflow(Strategy):
    """MULTI-TIMEFRAME TREND FOLLOWING + MOMENTUM CONFIRMATION + ORDER FLOW VALIDATION.

    LONG requires, on the 15m decision bar:

    * regime    4h regime is one of ``allowed_regimes`` (bullish by default),
    * h1_trend  1h EMA-fast > EMA-slow and 1h close above the 1h session VWAP,
    * h1_momentum 1h RSI > 50 and 1h MACD histogram > 0,
    * vwap_recovery 15m close above VWAP after trading below it within
                ``vwap_recovery_bars`` bars,
    * rsi       15m RSI within [rsi_min, rsi_max] (positive, not overbought),
    * macd      15m MACD histogram positive and rising,
    * relvol    15m relative volume >= ``relvol_min``,
    * orderflow taker-buy share of volume >= ``taker_buy_ratio_min`` and net taker
                delta > 0 over ``flow_window_bars`` (from kline taker-buy volume),
    * trigger   20-bar breakout, or a pullback to the 15m EMA-20 that closes back
                above it on an up bar (skipped if ``require_entry_trigger`` is false).

    SHORT is the exact mirror and is research output only.

    Spread and slippage are NOT checked here: historical order books do not exist, so
    the backtest charges modelled costs and the live decision engine applies the
    order-book liquidity verdict (Phase 4) before any paper order.
    """

    name: ClassVar[str] = "mtf_trend_momentum_orderflow"
    version: ClassVar[str] = "1"
    conditions: ClassVar[tuple[Condition, ...]] = (
        Condition("regime", "4h regime allows the side"),
        Condition("h1_trend", "1h EMA alignment and price vs 1h VWAP"),
        Condition("h1_momentum", "1h RSI and MACD histogram on the side"),
        Condition("vwap_recovery", "15m price reclaimed VWAP"),
        Condition("rsi", "15m RSI in the momentum band"),
        Condition("macd", "15m MACD histogram on the side and strengthening"),
        Condition("relvol", "15m relative volume confirms participation"),
        Condition("orderflow", "taker flow supports the side"),
        Condition("trigger", "breakout or pullback entry"),
    )
    required_columns: ClassVar[tuple[str, ...]] = (
        "regime",
        "h1_close",
        "h1_ema_fast",
        "h1_ema_slow",
        "h1_vwap",
        "h1_rsi",
        "h1_macd_hist",
        "close",
        "open",
        "low",
        "high",
        "vwap",
        "rsi",
        "macd_hist",
        "relvol",
        "taker_buy_ratio",
        "flow_delta",
        "breakout_up",
        "breakout_down",
        "ema_pullback",
        "atr",
    )
    params: TrendStrategyConfig

    def _conditions(self, frame: pd.DataFrame, side: str) -> dict[str, pd.Series]:
        p = self.params
        k = p.vwap_recovery_bars
        close, vwap = frame["close"], frame["vwap"]
        macd_hist = frame["macd_hist"]
        tbr = frame["taker_buy_ratio"]
        trigger = self._trigger(frame, side)
        if not p.require_entry_trigger:
            trigger = pd.Series(True, index=frame.index)
        if side == "long":
            allowed: set[str] = set(p.allowed_regimes)
            return {
                "regime": frame["regime"].isin(allowed),
                "h1_trend": (frame["h1_ema_fast"] > frame["h1_ema_slow"])
                & (frame["h1_close"] > frame["h1_vwap"]),
                "h1_momentum": (frame["h1_rsi"] > 50.0) & (frame["h1_macd_hist"] > 0.0),
                "vwap_recovery": (close > vwap) & _any_in_window(frame["low"] < vwap, k),
                "rsi": frame["rsi"].between(p.rsi_min, p.rsi_max),
                "macd": (macd_hist > 0.0) & (macd_hist > macd_hist.shift(1)),
                "relvol": frame["relvol"] >= p.relvol_min,
                "orderflow": (tbr >= p.taker_buy_ratio_min) & (frame["flow_delta"] > 0.0),
                "trigger": trigger,
            }
        allowed = set(mirror_regimes(p.allowed_regimes))
        return {
            "regime": frame["regime"].isin(allowed),
            "h1_trend": (frame["h1_ema_fast"] < frame["h1_ema_slow"])
            & (frame["h1_close"] < frame["h1_vwap"]),
            "h1_momentum": (frame["h1_rsi"] < 50.0) & (frame["h1_macd_hist"] < 0.0),
            "vwap_recovery": (close < vwap) & _any_in_window(frame["high"] > vwap, k),
            "rsi": frame["rsi"].between(100.0 - p.rsi_max, 100.0 - p.rsi_min),
            "macd": (macd_hist < 0.0) & (macd_hist < macd_hist.shift(1)),
            "relvol": frame["relvol"] >= p.relvol_min,
            "orderflow": (tbr <= 1.0 - p.taker_buy_ratio_min) & (frame["flow_delta"] < 0.0),
            "trigger": trigger,
        }

    def _breakout_and_pullback(self, frame: pd.DataFrame, side: str) -> tuple[pd.Series, pd.Series]:
        p = self.params
        k = p.vwap_recovery_bars
        ema_pb, atr = frame["ema_pullback"], frame["atr"]
        close, open_ = frame["close"], frame["open"]
        if side == "long":
            breakout = frame["breakout_up"] == 1.0
            touched = _any_in_window(frame["low"] <= ema_pb + p.pullback_atr_tolerance * atr, k)
            pullback = touched & (close > ema_pb) & (close > open_)
        else:
            breakout = frame["breakout_down"] == 1.0
            touched = _any_in_window(frame["high"] >= ema_pb - p.pullback_atr_tolerance * atr, k)
            pullback = touched & (close < ema_pb) & (close < open_)
        return breakout, pullback

    def _trigger(self, frame: pd.DataFrame, side: str) -> pd.Series:
        breakout, pullback = self._breakout_and_pullback(frame, side)
        return breakout | pullback

    def _entry(self, frame: pd.DataFrame, side: str) -> pd.Series:
        breakout, pullback = self._breakout_and_pullback(frame, side)
        labels = np.select(
            [breakout.to_numpy(), pullback.to_numpy()], ["breakout", "pullback"], default="other"
        )
        return pd.Series(labels, index=frame.index, dtype=object)


class MeanReversion(Strategy):
    """Experimental mean reversion, evaluated separately from the trend strategy.

    LONG requires: regime in ``allowed_regimes`` (sideways by default); close at or
    below the lower Bollinger band (%B <= ``bb_pct_b_max``); RSI <= ``rsi_max``; close at
    least ``vwap_dev_atr_min`` ATRs below VWAP; relative volume >= ``relvol_min``.
    SHORT mirrors it (research only).
    """

    name: ClassVar[str] = "mean_reversion"
    version: ClassVar[str] = "1"
    conditions: ClassVar[tuple[Condition, ...]] = (
        Condition("regime", "regime allows mean reversion"),
        Condition("bollinger", "close beyond the Bollinger band"),
        Condition("rsi", "RSI at an extreme"),
        Condition("vwap_deviation", "stretched away from VWAP in ATR units"),
        Condition("volume", "volume confirms the move"),
    )
    required_columns: ClassVar[tuple[str, ...]] = (
        "regime",
        "bb_pct_b",
        "rsi",
        "vwap_dev_atr",
        "relvol",
    )
    params: MeanReversionConfig

    def _conditions(self, frame: pd.DataFrame, side: str) -> dict[str, pd.Series]:
        p = self.params
        allowed: set[str] = set(
            p.allowed_regimes if side == "long" else mirror_regimes(p.allowed_regimes)
        )
        if side == "long":
            return {
                "regime": frame["regime"].isin(allowed),
                "bollinger": frame["bb_pct_b"] <= p.bb_pct_b_max,
                "rsi": frame["rsi"] <= p.rsi_max,
                "vwap_deviation": frame["vwap_dev_atr"] <= -p.vwap_dev_atr_min,
                "volume": frame["relvol"] >= p.relvol_min,
            }
        return {
            "regime": frame["regime"].isin(allowed),
            "bollinger": frame["bb_pct_b"] >= 1.0 - p.bb_pct_b_max,
            "rsi": frame["rsi"] >= 100.0 - p.rsi_max,
            "vwap_deviation": frame["vwap_dev_atr"] >= p.vwap_dev_atr_min,
            "volume": frame["relvol"] >= p.relvol_min,
        }


def _any_in_window(cond: pd.Series, n: int) -> pd.Series:
    """True if ``cond`` held on any of the last ``n`` bars (current included)."""
    return cond.astype(float).rolling(n, min_periods=1).max() == 1.0


def build_strategies(cfg: AppConfig) -> dict[str, Strategy]:
    """Instantiate the primary and enabled experimental strategies by name."""
    out: dict[str, Strategy] = {
        TrendMomentumOrderflow.name: TrendMomentumOrderflow(
            cfg.strategy.trend, cfg.indicators, cfg.regime
        )
    }
    if MeanReversion.name in cfg.strategy.experimental:
        out[MeanReversion.name] = MeanReversion(
            cfg.strategy.mean_reversion, cfg.indicators, cfg.regime
        )
    return out
