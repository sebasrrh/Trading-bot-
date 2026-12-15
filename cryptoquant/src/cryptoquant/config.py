"""Configuration loading and validation.

Sources, in order:

1. ``config/default.yaml`` (or ``CQ_CONFIG_FILE``): all tunable, non-secret parameters.
2. Optional ``CQ_CONFIG_OVERRIDE`` YAML, deep-merged on top.
3. Environment variables (and ``.env``): execution-mode flags and secrets ONLY.

Design rules enforced here:

* Unknown keys are errors (typos must not silently fall back to defaults).
* Secrets and execution-mode flags are rejected if they appear in YAML.
* Safety invariants (no leverage, no shorting, no averaging down, no martingale,
  no up-sizing to meet exchange minimums) are typed as literals: any other value
  fails validation and the system does not start.
* Malformed boolean env values are errors, not "probably false".
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator

from cryptoquant.core.errors import ConfigError
from cryptoquant.core.timeutils import Timeframe

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "default.yaml"

_FORBIDDEN_YAML_KEY_FRAGMENTS = (
    "secret",
    "api_key",
    "apikey",
    "password",
    "passphrase",
    "auth_token",
    "private_key",
)
_ENV_ONLY_KEYS = ("paper_trading", "live_trading_enabled", "live_trading_confirmation")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class AccountConfig(_Section):
    initial_capital: float = Field(gt=0)
    initial_capital_currency: str = "MXN"
    quote_currency: str = "USDT"
    # Fallback/initial FX rate. With fx_source=exchange the live USDT/MXN mid is used
    # for reporting once fetched; the fallback is only used to size the initial capital.
    mxn_per_quote: float = Field(gt=0)
    fx_source: Literal["static", "exchange"] = "exchange"
    fx_symbol: str = "USDT/MXN"

    @property
    def initial_capital_quote(self) -> float:
        """Initial capital converted to the quote currency using the configured FX rate."""
        if self.initial_capital_currency == self.quote_currency:
            return self.initial_capital
        return self.initial_capital / self.mxn_per_quote


class MarketConfig(_Section):
    exchange: Literal["binance"] = "binance"
    symbol: str = "BTC/USDT"
    market_type: Literal["spot"] = "spot"
    timeframes: tuple[Timeframe, ...] = tuple(Timeframe)
    decision_timeframe: Timeframe = Timeframe.M15

    @model_validator(mode="after")
    def _check(self) -> MarketConfig:
        base, sep, quote = self.symbol.partition("/")
        if not (sep and base and quote):
            raise ValueError(f"symbol must look like BASE/QUOTE, got {self.symbol!r}")
        if self.decision_timeframe not in self.timeframes:
            raise ValueError("decision_timeframe must be one of the collected timeframes")
        if len(set(self.timeframes)) != len(self.timeframes):
            raise ValueError("duplicate timeframes")
        return self


class RestConfig(_Section):
    max_retries: int = Field(6, ge=0, le=20)
    backoff_base_seconds: float = Field(1.0, gt=0)
    backoff_max_seconds: float = Field(60.0, gt=0)
    request_timeout_seconds: float = Field(10.0, gt=0, le=120)


class DataConfig(_Section):
    # Market-data-only endpoints (official; see docs/DATA.md). api.binance.com refuses
    # some regions with HTTP 451, these do not require an account.
    rest_base_url: str = "https://data-api.binance.vision/api/v3"
    ws_base_url: str = "wss://data-stream.binance.vision"
    archive_base_url: str = "https://data.binance.vision"
    candle_close_grace_seconds: float = Field(3.0, ge=0, le=60)
    # Most-recent closed candles allowed to be missing before data counts as stale.
    max_missing_recent_bars: int = Field(0, ge=0, le=10)
    max_clock_offset_ms: int = Field(1000, gt=0, le=60_000)
    orderbook_max_age_seconds: float = Field(5.0, gt=0, le=300)
    # REST /api/v3/depth accepts 1..7500 (weight 5 up to 100 levels).
    orderbook_depth_levels: int = Field(20, ge=1, le=5000)
    # The partial book depth stream only offers 5, 10 or 20 levels.
    stream_depth_levels: Literal[5, 10, 20] = 20
    # "diff": full local book from the diff-depth stream (Phase 4 default);
    # "partial": top-N partial book only (coverage under 1 bps for BTC/USDT).
    depth_stream: Literal["diff", "partial"] = "diff"
    min_history_bars: int = Field(400, ge=50)
    stream_stale_seconds: float = Field(30.0, gt=0, le=600)
    ws_max_connection_hours: float = Field(23.0, gt=0, lt=24)
    orderbook_snapshot_interval_seconds: float = Field(60.0, gt=0)
    metadata_refresh_minutes: float = Field(360.0, gt=0)
    fx_refresh_minutes: float = Field(5.0, gt=0)
    # Stop issuing REST calls once this share of the per-minute weight budget is used.
    max_weight_utilisation: float = Field(0.6, gt=0, le=0.9)
    rest: RestConfig = RestConfig()


class LiquidityConfig(_Section):
    max_spread_bps: float = Field(gt=0)
    depth_band_bps: float = Field(gt=0)
    min_depth_quote: float = Field(ge=0)
    max_participation_of_depth: float = Field(gt=0, le=1)
    max_slippage_bps: float = Field(gt=0)
    max_book_age_ms: int = Field(2000, gt=0)
    max_stream_silence_ms: int = Field(5000, gt=0)
    min_levels_per_side: int = Field(20, ge=1)
    abnormal_spread_multiple: float = Field(5.0, gt=1)
    abnormal_spread_floor_bps: float = Field(1.0, ge=0)
    depth_collapse_fraction: float = Field(0.2, gt=0, lt=1)
    max_mid_range_bps: float = Field(30.0, gt=0)
    volatility_window_seconds: int = Field(60, ge=1)
    baseline_window_seconds: int = Field(900, ge=10)
    min_baseline_samples: int = Field(30, ge=1)
    max_ticker_book_divergence_bps: float = Field(5.0, gt=0)
    depth_bands_bps: tuple[float, ...] = (1.0, 5.0, 10.0, 25.0, 50.0)
    depth_levels: tuple[int, ...] = (1, 5, 10, 20)
    snapshot_levels: int = Field(1000, ge=5, le=5000)
    min_coverage_bps: float = Field(15.0, gt=0)
    store_levels: int = Field(100, ge=1, le=5000)
    probe_notionals_quote: tuple[float, ...] = (25.0, 1000.0, 10000.0, 100000.0, 1000000.0)
    probe_interval_seconds: int = Field(15, ge=1)

    @model_validator(mode="after")
    def _check(self) -> LiquidityConfig:
        if self.min_coverage_bps < self.depth_band_bps:
            raise ValueError(
                "min_coverage_bps must be >= depth_band_bps, otherwise band "
                "depth would routinely be a lower bound"
            )
        if self.volatility_window_seconds > self.baseline_window_seconds:
            raise ValueError("volatility window longer than the baseline window")
        return self


class CostConfig(_Section):
    taker_fee_bps: float = Field(ge=0)
    maker_fee_bps: float = Field(ge=0)
    latency_slippage_bps: float = Field(ge=0)
    modelled_half_spread_bps: float = Field(0.5, ge=0)
    modelled_impact_bps: float = Field(0.5, ge=0)
    latency_ms: int = Field(ge=0)
    fee_stress_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0)
    slippage_stress_multipliers: tuple[float, ...] = (1.0, 2.0, 4.0)

    @property
    def round_trip_taker_bps(self) -> float:
        return 2 * self.taker_fee_bps


class RiskConfig(_Section):
    risk_per_trade_pct: float = Field(gt=0, le=2.0)
    max_exposure_pct: float = Field(gt=0, le=100.0)
    max_open_positions: int = Field(1, ge=1, le=3)
    max_daily_loss_pct: float = Field(gt=0, le=10.0)
    max_drawdown_pct: float = Field(gt=0, le=50.0)
    max_consecutive_losses: int = Field(ge=1, le=20)
    abnormal_loss_r_multiple: float = Field(gt=1.0)
    cooldown_minutes: int = Field(ge=0)
    min_reward_to_risk: float = Field(ge=1.0)
    trailing_stop_enabled: bool = False
    trailing_stop_atr_multiple: float = Field(2.0, gt=0)
    # Invariants: typed as literals so any other value is a validation error.
    leverage: Literal[1] = 1
    allow_short: Literal[False] = False
    allow_averaging_down: Literal[False] = False
    allow_martingale: Literal[False] = False
    allow_size_up_to_exchange_minimum: Literal[False] = False

    @model_validator(mode="after")
    def _check(self) -> RiskConfig:
        if self.risk_per_trade_pct >= self.max_daily_loss_pct:
            raise ValueError("risk_per_trade_pct must be below max_daily_loss_pct")
        if self.max_daily_loss_pct > self.max_drawdown_pct:
            raise ValueError("max_daily_loss_pct must not exceed max_drawdown_pct")
        return self


class DecisionConfig(_Section):
    min_expected_net_return_bps: float = Field(ge=0)
    min_calibrated_probability: float = Field(gt=0.5, lt=1.0)
    require_validated_model: bool = True


class IndicatorConfig(_Section):
    ema_fast: int = Field(50, ge=2)
    ema_slow: int = Field(200, ge=3)
    ema_pullback: int = Field(20, ge=2)
    rsi_period: int = Field(14, ge=2)
    macd_fast: int = Field(12, ge=2)
    macd_slow: int = Field(26, ge=3)
    macd_signal: int = Field(9, ge=2)
    atr_period: int = Field(14, ge=2)
    adx_period: int = Field(14, ge=2)
    bb_period: int = Field(20, ge=2)
    bb_std: float = Field(2.0, gt=0)
    relvol_period: int = Field(20, ge=2)
    breakout_lookback: int = Field(20, ge=2)
    pivot_k: int = Field(2, ge=1)
    flow_window_bars: int = Field(4, ge=1)
    ema_slope_bars: int = Field(3, ge=1)
    return_vol_window: int = Field(96, ge=10)
    gap_lookback_bars: int = Field(50, ge=1)

    @model_validator(mode="after")
    def _check(self) -> IndicatorConfig:
        if self.ema_fast >= self.ema_slow:
            raise ValueError("ema_fast must be shorter than ema_slow")
        if self.macd_fast >= self.macd_slow:
            raise ValueError("macd_fast must be shorter than macd_slow")
        return self


class RegimeConfig(_Section):
    adx_trend_min: float = Field(20.0, ge=0, le=100)
    adx_strong_min: float = Field(25.0, ge=0, le=100)
    high_vol_percentile: float = Field(0.9, gt=0.5, le=1.0)
    vol_percentile_window_bars: int = Field(2190, ge=10)
    vol_percentile_min_bars: int = Field(540, ge=10)
    abnormal_tr_atr_mult: float = Field(4.0, gt=1)
    abnormal_return_sigma: float = Field(6.0, gt=1)

    @model_validator(mode="after")
    def _check(self) -> RegimeConfig:
        if self.adx_strong_min < self.adx_trend_min:
            raise ValueError("adx_strong_min must be >= adx_trend_min")
        if self.vol_percentile_min_bars > self.vol_percentile_window_bars:
            raise ValueError("vol_percentile_min_bars exceeds vol_percentile_window_bars")
        return self


RegimeName = Literal[
    "strong_bullish",
    "weak_bullish",
    "strong_bearish",
    "weak_bearish",
    "sideways",
    "high_volatility",
    "abnormal",
    "unknown",
]
# Never tradable: the spec forbids forcing trades in abnormal markets, and "unknown"
# means the inputs were missing.
_NEVER_TRADABLE = frozenset({"abnormal", "unknown"})


class TrendStrategyConfig(_Section):
    allowed_regimes: tuple[RegimeName, ...] = ("strong_bullish", "weak_bullish")
    vwap_recovery_bars: int = Field(4, ge=1)
    rsi_min: float = Field(50.0, ge=0, le=100)
    rsi_max: float = Field(70.0, ge=0, le=100)
    relvol_min: float = Field(1.2, ge=0)
    taker_buy_ratio_min: float = Field(0.52, ge=0, le=1)
    pullback_atr_tolerance: float = Field(0.25, ge=0)
    require_entry_trigger: bool = True

    @model_validator(mode="after")
    def _check(self) -> TrendStrategyConfig:
        bad = (set(self.allowed_regimes) & _NEVER_TRADABLE) | (
            set(self.allowed_regimes) & {"sideways"}
        )
        if bad:
            raise ValueError(f"trend strategy may not trade in regimes {sorted(bad)}")
        if not self.allowed_regimes:
            raise ValueError("allowed_regimes is empty")
        if self.rsi_min >= self.rsi_max:
            raise ValueError("rsi_min must be below rsi_max")
        return self


class MeanReversionConfig(_Section):
    allowed_regimes: tuple[RegimeName, ...] = ("sideways",)
    rsi_max: float = Field(30.0, ge=0, le=100)
    bb_pct_b_max: float = 0.0
    vwap_dev_atr_min: float = Field(1.5, ge=0)
    relvol_min: float = Field(1.0, ge=0)

    @model_validator(mode="after")
    def _check(self) -> MeanReversionConfig:
        bad = set(self.allowed_regimes) & _NEVER_TRADABLE
        if bad:
            raise ValueError(f"mean reversion may not trade in regimes {sorted(bad)}")
        if not self.allowed_regimes:
            raise ValueError("allowed_regimes is empty")
        return self


class StrategyConfig(_Section):
    primary: Literal["mtf_trend_momentum_orderflow"] = "mtf_trend_momentum_orderflow"
    experimental: tuple[Literal["mean_reversion"], ...] = ()
    trend: TrendStrategyConfig = TrendStrategyConfig()
    mean_reversion: MeanReversionConfig = MeanReversionConfig()


class ExitRulesConfig(_Section):
    """How a simulated long position is closed (docs/BACKTEST_PROTOCOL.md section 4)."""

    stop_atr: float = Field(gt=0)
    # Take-profit at reward_risk x stop distance; None = no take-profit.
    reward_risk: float | None = Field(None, gt=0)
    # "bb_mid": sell at the next open once a bar closes at or above the Bollinger mid.
    target: Literal["none", "bb_mid"] = "none"
    max_hold_bars: int = Field(ge=1)


class BacktestPeriod(_Section):
    name: str
    start: str  # ISO date, UTC, inclusive
    end: str  # ISO date, UTC, exclusive

    @property
    def start_ms(self) -> int:
        return _iso_ms(self.start)

    @property
    def end_ms(self) -> int:
        return _iso_ms(self.end)


def _iso_ms(value: str) -> int:
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp() * 1000)


_TREND_GRID: dict[str, tuple[float, ...]] = {
    "rsi_min": (45.0, 50.0, 55.0),
    "relvol_min": (1.0, 1.2, 1.5),
    "taker_buy_ratio_min": (0.50, 0.52, 0.55),
    "stop_atr": (1.5, 2.0, 3.0),
    "reward_risk": (1.5, 2.0, 3.0),
    "max_hold_bars": (48, 96, 192),
}
_MR_GRID: dict[str, tuple[float, ...]] = {
    "rsi_max": (25.0, 30.0, 35.0),
    "vwap_dev_atr_min": (1.0, 1.5, 2.0),
    "relvol_min": (0.8, 1.0, 1.2),
    "stop_atr": (1.5, 2.0, 3.0),
    "max_hold_bars": (16, 32, 64),
}


class BacktestConfig(_Section):
    """Phase 5 evaluation settings. Changing any of these after results were seen must
    be recorded in docs/BACKTEST_PROTOCOL.md section 9."""

    periods: tuple[BacktestPeriod, ...] = (
        BacktestPeriod(name="train", start="2018-09-01", end="2023-01-01"),
        BacktestPeriod(name="validation", start="2023-01-01", end="2025-01-01"),
        BacktestPeriod(name="test", start="2025-01-01", end="2026-12-15"),
    )
    sealed_period: str = "test"
    exits: dict[str, ExitRulesConfig] = {
        "mtf_trend_momentum_orderflow": ExitRulesConfig(
            stop_atr=2.0, reward_risk=2.0, max_hold_bars=96
        ),
        "mean_reversion": ExitRulesConfig(stop_atr=2.0, target="bb_mid", max_hold_bars=32),
    }
    # Trades entering less than this many bars after the previous exit share an episode.
    episode_gap_bars: int = Field(96, ge=0)
    bootstrap_samples: int = Field(10_000, ge=100)
    block_bootstrap_mean_days: int = Field(10, ge=1)
    block_bootstrap_samples: int = Field(2_000, ge=100)
    random_null_simulations: int = Field(1_000, ge=10)
    seed: int = 42
    # Exchange filters (BTCUSDT, verified in Phase 2 market-data metadata).
    min_notional_quote: float = Field(5.0, gt=0)
    qty_step: float = Field(1e-5, gt=0)
    # Fee x / slippage x scenarios. (0, 0) is the gross result.
    fee_multipliers: tuple[float, ...] = (0.0, 1.0, 1.5, 2.0)
    slippage_multipliers: tuple[float, ...] = (0.0, 1.0, 2.0, 4.0)
    walk_forward_first_fold: str = "2019-07-01"
    walk_forward_fold_months: int = Field(6, ge=1)
    walk_forward_min_trades: int = Field(20, ge=1)
    grids: dict[str, dict[str, tuple[float, ...]]] = {
        "mtf_trend_momentum_orderflow": _TREND_GRID,
        "mean_reversion": _MR_GRID,
    }

    @model_validator(mode="after")
    def _check(self) -> BacktestConfig:
        names = [p.name for p in self.periods]
        if len(set(names)) != len(names):
            raise ValueError("backtest period names must be unique")
        for a, b in zip(self.periods, self.periods[1:], strict=False):
            if a.end_ms != b.start_ms:
                raise ValueError(f"periods {a.name} and {b.name} are not contiguous")
        for p in self.periods:
            if p.start_ms >= p.end_ms:
                raise ValueError(f"period {p.name} is empty")
        if self.sealed_period != names[-1]:
            raise ValueError("the sealed period must be the last (most recent) period")
        if 0.0 in self.fee_multipliers and 0.0 not in self.slippage_multipliers:
            raise ValueError("a gross (0, 0) scenario needs 0 in both multiplier lists")
        return self

    def period(self, name: str) -> BacktestPeriod:
        for p in self.periods:
            if p.name == name:
                return p
        raise KeyError(name)


class ForwardConfig(_Section):
    """Phase 6 forward validation (docs/FORWARD_PROTOCOL.md). Part of the frozen
    fingerprint: changing any value after the freeze stops the experiment."""

    ledger_dir: str = "forward_ledger"  # relative to the project root, tracked in git
    observe_seconds: float = Field(90.0, ge=20.0)  # live book observed before each check
    # A paper order is only simulated if the run happens within this delay after the
    # 4h decision; otherwise the decision is recorded as not executed (no run in time).
    max_execution_delay_minutes: int = Field(60, ge=5)
    min_trades_preliminary: int = Field(10, ge=1)
    min_trades_statistical: int = Field(30, ge=1)
    initial_weeks: int = Field(12, ge=1)
    extension_weeks: int = Field(12, ge=1)


class MLConfig(_Section):
    random_seed: int = 42
    label_horizon_bars: int = Field(ge=1)
    embargo_bars: int = Field(ge=0)
    validation_fraction: float = Field(gt=0, lt=0.5)
    test_fraction: float = Field(gt=0, lt=0.5)
    walk_forward_folds: int = Field(ge=2, le=50)

    @model_validator(mode="after")
    def _check(self) -> MLConfig:
        if self.embargo_bars < self.label_horizon_bars:
            raise ValueError(
                "embargo_bars must be >= label_horizon_bars, otherwise training labels "
                "overlap the evaluation window (leakage)"
            )
        if self.validation_fraction + self.test_fraction >= 0.8:
            raise ValueError("validation_fraction + test_fraction leave too little training data")
        return self


class NewsConfig(_Section):
    enabled: bool = False
    llm_provider: Literal["none", "anthropic"] = "none"
    llm_model: str | None = None
    dedup_similarity_threshold: float = Field(0.85, gt=0, le=1)
    use_in_backtests: bool = False

    @model_validator(mode="after")
    def _check(self) -> NewsConfig:
        if self.llm_provider != "none" and not self.llm_model:
            raise ValueError("llm_model is required when llm_provider is set")
        return self


class ProviderToggle(_Section):
    enabled: bool = False


class ProvidersConfig(_Section):
    coinglass: ProviderToggle = ProviderToggle()
    coingecko: ProviderToggle = ProviderToggle()
    cryptopanic: ProviderToggle = ProviderToggle()
    fred: ProviderToggle = ProviderToggle()


class PathsConfig(_Section):
    data_dir: Path = Path("data")
    models_subdir: str = "models"
    kill_switch_file: str = "KILL_SWITCH"

    @property
    def models_dir(self) -> Path:
        return self.data_dir / self.models_subdir

    @property
    def kill_switch_path(self) -> Path:
        return self.data_dir / self.kill_switch_file


class DatabaseConfig(_Section):
    url: str
    echo: bool = False


class LoggingConfig(_Section):
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_format: bool = Field(True, alias="json")
    file: str | None = "logs/cryptoquant.log"
    max_bytes: int = Field(10 * 1024 * 1024, gt=0)
    backup_count: int = Field(5, ge=0)

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class EnvSettings(_Section):
    """Execution flags and secrets. Populated from the environment only."""

    paper_trading: bool = True
    live_trading_enabled: bool = False
    live_trading_confirmation: SecretStr | None = None
    binance_api_key: SecretStr | None = None
    binance_api_secret: SecretStr | None = None
    coinglass_api_key: SecretStr | None = None
    cryptopanic_auth_token: SecretStr | None = None
    fred_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None

    @property
    def has_exchange_credentials(self) -> bool:
        return self.binance_api_key is not None and self.binance_api_secret is not None

    def secret_values(self) -> list[str]:
        """Plain secret values, used only to redact them from logs."""
        out: list[str] = []
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, SecretStr):
                out.append(value.get_secret_value())
        return out


class AppConfig(_Section):
    account: AccountConfig
    market: MarketConfig
    data: DataConfig
    liquidity: LiquidityConfig
    costs: CostConfig
    risk: RiskConfig
    decision: DecisionConfig
    indicators: IndicatorConfig = IndicatorConfig()
    regime: RegimeConfig = RegimeConfig()
    strategy: StrategyConfig
    ml: MLConfig
    backtest: BacktestConfig = BacktestConfig()
    forward: ForwardConfig = ForwardConfig()
    news: NewsConfig
    providers: ProvidersConfig
    paths: PathsConfig
    database: DatabaseConfig
    logging: LoggingConfig
    env: EnvSettings = EnvSettings()


# --------------------------------------------------------------------------- loading

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})


def parse_bool(name: str, value: str | None, default: bool) -> bool:
    """Strict boolean parsing. Unrecognised values abort startup (fail closed)."""
    if value is None or value.strip() == "":
        return default
    v = value.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise ConfigError(f"{name}={value!r} is not a valid boolean (use true/false)")


def _secret(env: Mapping[str, str | None], name: str) -> SecretStr | None:
    value = env.get(name)
    if value is None or value.strip() == "":
        return None
    return SecretStr(value.strip())


def load_env_settings(env: Mapping[str, str | None]) -> EnvSettings:
    return EnvSettings(
        paper_trading=parse_bool("PAPER_TRADING", env.get("PAPER_TRADING"), True),
        live_trading_enabled=parse_bool(
            "LIVE_TRADING_ENABLED", env.get("LIVE_TRADING_ENABLED"), False
        ),
        live_trading_confirmation=_secret(env, "LIVE_TRADING_CONFIRMATION"),
        binance_api_key=_secret(env, "BINANCE_API_KEY"),
        binance_api_secret=_secret(env, "BINANCE_API_SECRET"),
        coinglass_api_key=_secret(env, "COINGLASS_API_KEY"),
        cryptopanic_auth_token=_secret(env, "CRYPTOPANIC_AUTH_TOKEN"),
        fred_api_key=_secret(env, "FRED_API_KEY"),
        anthropic_api_key=_secret(env, "ANTHROPIC_API_KEY"),
    )


def _check_yaml_keys(node: Any, path: str = "") -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            k = str(key).lower()
            here = f"{path}.{key}" if path else str(key)
            if any(f in k for f in _FORBIDDEN_YAML_KEY_FRAGMENTS):
                raise ConfigError(f"secret-like key {here!r} found in YAML; use the environment")
            if k in _ENV_ONLY_KEYS:
                raise ConfigError(
                    f"{here!r} is an execution-mode flag and may only be set via environment"
                )
            _check_yaml_keys(value, here)
    elif isinstance(node, list):
        for i, item in enumerate(node):
            _check_yaml_keys(item, f"{path}[{i}]")


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"config file {path} must contain a mapping at top level")
    return data


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve(path_value: str | Path, root: Path) -> Path:
    p = Path(path_value).expanduser()
    return p if p.is_absolute() else (root / p).resolve()


def load_config(
    config_path: str | Path | None = None,
    env: Mapping[str, str | None] | None = None,
    *,
    use_dotenv: bool = True,
) -> AppConfig:
    """Load, merge and validate configuration. Raises ``ConfigError`` on any problem.

    ``env`` defaults to ``os.environ`` merged over ``.env`` (real environment wins).
    Pass an explicit mapping in tests for full isolation.
    """
    if env is None:
        merged: dict[str, str | None] = {}
        if use_dotenv:
            merged.update(dotenv_values(PROJECT_ROOT / ".env"))
        merged.update(os.environ)
        env = merged

    path = Path(config_path or env.get("CQ_CONFIG_FILE") or DEFAULT_CONFIG_PATH)
    raw = _read_yaml(_resolve(path, PROJECT_ROOT))
    override = env.get("CQ_CONFIG_OVERRIDE")
    if override:
        raw = _deep_merge(raw, _read_yaml(_resolve(override, PROJECT_ROOT)))
    _check_yaml_keys(raw)
    if "env" in raw:
        raise ConfigError("'env' section is populated from the environment, not YAML")

    paths_raw = dict(raw.get("paths") or {})
    data_dir = _resolve(env.get("CQ_DATA_DIR") or paths_raw.get("data_dir", "data"), PROJECT_ROOT)
    paths_raw["data_dir"] = data_dir
    raw["paths"] = paths_raw

    db_raw = dict(raw.get("database") or {})
    if "url" in db_raw:
        db_raw["url"] = str(db_raw["url"]).replace("{data_dir}", data_dir.as_posix())
    raw["database"] = db_raw

    try:
        return AppConfig(**raw, env=load_env_settings(env))
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration:\n{exc}") from exc
