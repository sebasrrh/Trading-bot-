"""Domain value types and enumerations shared by all components."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from cryptoquant.core.errors import DataValidationError
from cryptoquant.core.timeutils import Timeframe, candle_close_ms, is_aligned


class Action(StrEnum):
    """Final output of the decision engine. SHORT is intentionally absent (spot only)."""

    LONG = "LONG"
    NO_TRADE = "NO_TRADE"


class SignalDirection(StrEnum):
    """Research-level direction. SHORT signals are computed for study, never executed."""

    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class Regime(StrEnum):
    STRONG_BULLISH = "strong_bullish"
    WEAK_BULLISH = "weak_bullish"
    STRONG_BEARISH = "strong_bearish"
    WEAK_BEARISH = "weak_bearish"
    SIDEWAYS = "sideways"
    HIGH_VOLATILITY = "high_volatility"
    ABNORMAL = "abnormal"
    UNKNOWN = "unknown"


class OrderSide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class OrderType(StrEnum):
    MARKET = "market"
    LIMIT = "limit"


class OrderStatus(StrEnum):
    NEW = "new"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class LiquidityRole(StrEnum):
    MAKER = "maker"
    TAKER = "taker"


class ExitReason(StrEnum):
    STOP_LOSS = "stop_loss"
    TAKE_PROFIT = "take_profit"
    TRAILING_STOP = "trailing_stop"
    TIME_EXIT = "time_exit"
    RISK_HALT = "risk_halt"
    MANUAL = "manual"


class RejectionCode(StrEnum):
    """Why a trade was not taken. Every NO_TRADE decision records one or more."""

    TRADING_HALTED = "trading_halted"
    DATA_STALE = "data_stale"
    DATA_INCOMPLETE = "data_incomplete"
    CLOCK_SKEW = "clock_skew"
    INSUFFICIENT_HISTORY = "insufficient_history"
    NO_SIGNAL = "no_signal"
    REGIME_FILTER = "regime_filter"
    MODEL_UNAVAILABLE = "model_unavailable"
    MODEL_UNCERTAIN = "model_uncertain"
    EDGE_BELOW_COSTS = "edge_below_costs"
    REWARD_RISK_TOO_LOW = "reward_risk_too_low"
    SPREAD_TOO_WIDE = "spread_too_wide"
    INSUFFICIENT_DEPTH = "insufficient_depth"
    SLIPPAGE_TOO_HIGH = "slippage_too_high"
    BELOW_EXCHANGE_MINIMUM = "below_exchange_minimum"
    EXPOSURE_LIMIT = "exposure_limit"
    DAILY_LOSS_LIMIT = "daily_loss_limit"
    DRAWDOWN_LIMIT = "drawdown_limit"
    CONSECUTIVE_LOSSES = "consecutive_losses"
    COOLDOWN = "cooldown"
    POSITION_ALREADY_OPEN = "position_already_open"


class RiskEventType(StrEnum):
    KILL_SWITCH = "kill_switch"
    CIRCUIT_BREAKER = "circuit_breaker"
    DAILY_LOSS_LIMIT = "daily_loss_limit"
    DRAWDOWN_LIMIT = "drawdown_limit"
    CONSECUTIVE_LOSSES = "consecutive_losses"
    COOLDOWN = "cooldown"
    DATA_FAILURE = "data_failure"
    SAFETY_CHECK_FAILED = "safety_check_failed"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class Candle:
    """A FINALIZED OHLCV candle. Incomplete candles must never be constructed as this type."""

    exchange: str
    symbol: str
    timeframe: Timeframe
    open_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    quote_volume: float | None = None
    trade_count: int | None = None
    taker_buy_base_volume: float | None = None
    taker_buy_quote_volume: float | None = None

    def __post_init__(self) -> None:
        prices = (self.open, self.high, self.low, self.close)
        if not all(math.isfinite(p) and p > 0 for p in prices):
            raise DataValidationError(f"non-positive or non-finite price in {self!r}")
        if self.high < max(self.open, self.close, self.low):
            raise DataValidationError(f"high below open/close/low in {self!r}")
        if self.low > min(self.open, self.close):
            raise DataValidationError(f"low above open/close in {self!r}")
        if not (math.isfinite(self.volume) and self.volume >= 0):
            raise DataValidationError(f"invalid volume in {self!r}")
        if self.taker_buy_base_volume is not None and not (
            0 <= self.taker_buy_base_volume <= self.volume * (1 + 1e-9)
        ):
            raise DataValidationError(f"taker buy volume outside [0, volume] in {self!r}")
        if not is_aligned(self.open_time_ms, self.timeframe):
            raise DataValidationError(f"open time not aligned to {self.timeframe} in {self!r}")

    @property
    def close_time_ms(self) -> int:
        """Exclusive close time (next candle's open)."""
        return candle_close_ms(self.open_time_ms, self.timeframe)
