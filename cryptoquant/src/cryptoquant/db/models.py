"""Persistent schema (SQLite now, PostgreSQL-compatible).

Conventions:

* All timestamps are ``BIGINT`` UTC epoch milliseconds (``*_ms`` columns). No
  timezone ambiguity, exact ordering, identical on SQLite and PostgreSQL.
* Every table that receives repeated writes has a natural unique key, so re-running
  an ingestion or recovering after a crash cannot create duplicates.
* Orders carry a deterministic ``client_order_id``; a second submission of the same
  intent collides on the unique constraint instead of creating a second order.
* Prices and quantities are floats (IEEE double). Rounding to exchange precision is
  done with ``Decimal`` in the execution layer before values are persisted.
"""

from __future__ import annotations

from typing import Any, ClassVar

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

SCHEMA_VERSION = 2


class Base(DeclarativeBase):
    type_annotation_map: ClassVar[dict[Any, Any]] = {dict[str, Any]: JSON, list[Any]: JSON}


# ----------------------------------------------------------------------- market data


class CandleRow(Base):
    """Finalized OHLCV candles only."""

    __tablename__ = "candles"
    __table_args__ = (
        UniqueConstraint("exchange", "symbol", "timeframe", "open_time_ms", name="uq_candle"),
        Index("ix_candles_lookup", "symbol", "timeframe", "open_time_ms"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    exchange: Mapped[str] = mapped_column(String(32))
    symbol: Mapped[str] = mapped_column(String(32))
    timeframe: Mapped[str] = mapped_column(String(8))
    open_time_ms: Mapped[int] = mapped_column(BigInteger)
    open: Mapped[float] = mapped_column(Float)
    high: Mapped[float] = mapped_column(Float)
    low: Mapped[float] = mapped_column(Float)
    close: Mapped[float] = mapped_column(Float)
    volume: Mapped[float] = mapped_column(Float)
    quote_volume: Mapped[float | None] = mapped_column(Float)
    trade_count: Mapped[int | None] = mapped_column(Integer)
    taker_buy_base_volume: Mapped[float | None] = mapped_column(Float)
    taker_buy_quote_volume: Mapped[float | None] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(32), default="rest")
    ingested_at_ms: Mapped[int] = mapped_column(BigInteger)


class TradeFlowBarRow(Base):
    """Per-interval aggregation of public trades (taker buy/sell volume, CVD inputs).

    Raw aggregated trades are not stored row-by-row: BTC/USDT prints millions per day.
    """

    __tablename__ = "trade_flow_bars"
    __table_args__ = (
        UniqueConstraint("exchange", "symbol", "interval", "bucket_start_ms", name="uq_flow"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    exchange: Mapped[str] = mapped_column(String(32))
    symbol: Mapped[str] = mapped_column(String(32))
    interval: Mapped[str] = mapped_column(String(8))
    bucket_start_ms: Mapped[int] = mapped_column(BigInteger)
    taker_buy_base: Mapped[float] = mapped_column(Float)
    taker_sell_base: Mapped[float] = mapped_column(Float)
    taker_buy_quote: Mapped[float] = mapped_column(Float)
    taker_sell_quote: Mapped[float] = mapped_column(Float)
    trade_count: Mapped[int] = mapped_column(Integer)
    first_trade_id: Mapped[int | None] = mapped_column(BigInteger)
    last_trade_id: Mapped[int | None] = mapped_column(BigInteger)
    complete: Mapped[bool] = mapped_column(Boolean, default=False)


class OrderBookSnapshotRow(Base):
    __tablename__ = "orderbook_snapshots"
    __table_args__ = (
        UniqueConstraint("exchange", "symbol", "local_ts_ms", name="uq_ob_snapshot"),
        Index("ix_ob_symbol_ts", "symbol", "local_ts_ms"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    exchange: Mapped[str] = mapped_column(String(32))
    symbol: Mapped[str] = mapped_column(String(32))
    exchange_ts_ms: Mapped[int | None] = mapped_column(BigInteger)
    local_ts_ms: Mapped[int] = mapped_column(BigInteger)
    last_update_id: Mapped[int | None] = mapped_column(BigInteger)
    best_bid: Mapped[float] = mapped_column(Float)
    best_ask: Mapped[float] = mapped_column(Float)
    spread_bps: Mapped[float] = mapped_column(Float)
    bid_depth_quote: Mapped[float | None] = mapped_column(Float)
    ask_depth_quote: Mapped[float | None] = mapped_column(Float)
    imbalance: Mapped[float | None] = mapped_column(Float)
    # Top-N levels as [[price, qty], ...]
    bids: Mapped[list[Any]] = mapped_column(JSON)
    asks: Mapped[list[Any]] = mapped_column(JSON)
    # v2: provenance and completeness. ``source`` is a BookSource value; coverage is how
    # far from mid each side is known to be complete. Band depth beyond the coverage is
    # a lower bound. Rows written by schema v1 came from the 20-level partial stream.
    source: Mapped[str | None] = mapped_column(String(32))
    bid_coverage_bps: Mapped[float | None] = mapped_column(Float)
    ask_coverage_bps: Mapped[float | None] = mapped_column(Float)
    metrics: Mapped[dict[str, Any] | None] = mapped_column(JSON)


class MarketMetadataRow(Base):
    """Exchange symbol filters, re-fetched periodically. Latest row is authoritative."""

    __tablename__ = "market_metadata"
    __table_args__ = (UniqueConstraint("exchange", "symbol", "fetched_at_ms", name="uq_meta"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    exchange: Mapped[str] = mapped_column(String(32))
    symbol: Mapped[str] = mapped_column(String(32))
    fetched_at_ms: Mapped[int] = mapped_column(BigInteger)
    status: Mapped[str | None] = mapped_column(String(32))
    tick_size: Mapped[float | None] = mapped_column(Float)
    step_size: Mapped[float | None] = mapped_column(Float)
    min_qty: Mapped[float | None] = mapped_column(Float)
    max_qty: Mapped[float | None] = mapped_column(Float)
    min_notional: Mapped[float | None] = mapped_column(Float)
    max_notional: Mapped[float | None] = mapped_column(Float)
    maker_fee_bps: Mapped[float | None] = mapped_column(Float)
    taker_fee_bps: Mapped[float | None] = mapped_column(Float)
    raw: Mapped[dict[str, Any]] = mapped_column(JSON)


class DerivativesMetricRow(Base):
    """Long format: a missing metric is a missing row, never an invented value."""

    __tablename__ = "derivatives_metrics"
    __table_args__ = (
        UniqueConstraint("provider", "symbol", "metric", "ts_ms", name="uq_deriv"),
        Index("ix_deriv_lookup", "symbol", "metric", "ts_ms"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    provider: Mapped[str] = mapped_column(String(32))
    symbol: Mapped[str] = mapped_column(String(32))
    metric: Mapped[str] = mapped_column(String(64))
    ts_ms: Mapped[int] = mapped_column(BigInteger)
    # When we could first have known this value (publication / collection time).
    available_at_ms: Mapped[int] = mapped_column(BigInteger)
    value: Mapped[float] = mapped_column(Float)


class MacroObservationRow(Base):
    """Point-in-time macro data: one row per (series, date, vintage) to avoid revision leakage."""

    __tablename__ = "macro_observations"
    __table_args__ = (
        UniqueConstraint("series_id", "observation_date", "realtime_start", name="uq_macro"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    series_id: Mapped[str] = mapped_column(String(64))
    observation_date: Mapped[str] = mapped_column(String(10))
    realtime_start: Mapped[str] = mapped_column(String(10))
    value: Mapped[float | None] = mapped_column(Float)


class NewsEventRow(Base):
    __tablename__ = "news_events"
    __table_args__ = (
        UniqueConstraint("url", name="uq_news_url"),
        Index("ix_news_published", "published_at_ms"),
        Index("ix_news_cluster", "cluster_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    # Publications about the same underlying event share a cluster; only the
    # cluster counts as one signal.
    cluster_id: Mapped[str | None] = mapped_column(String(64))
    headline: Mapped[str] = mapped_column(Text)
    publisher: Mapped[str | None] = mapped_column(String(128))
    url: Mapped[str] = mapped_column(Text)
    published_at_ms: Mapped[int] = mapped_column(BigInteger)
    collected_at_ms: Mapped[int] = mapped_column(BigInteger)
    asset: Mapped[str | None] = mapped_column(String(32))
    category: Mapped[str | None] = mapped_column(String(64))
    sentiment: Mapped[str | None] = mapped_column(String(16))
    confidence: Mapped[float | None] = mapped_column(Float)
    importance: Mapped[float | None] = mapped_column(Float)
    potential_impact: Mapped[str | None] = mapped_column(Text)
    already_known: Mapped[bool | None] = mapped_column(Boolean)
    classifier: Mapped[str | None] = mapped_column(String(128))
    raw: Mapped[dict[str, Any] | None] = mapped_column(JSON)


class DataQualityEventRow(Base):
    __tablename__ = "data_quality_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts_ms: Mapped[int] = mapped_column(BigInteger, index=True)
    source: Mapped[str] = mapped_column(String(64))
    symbol: Mapped[str | None] = mapped_column(String(32))
    timeframe: Mapped[str | None] = mapped_column(String(8))
    issue: Mapped[str] = mapped_column(String(64))
    details: Mapped[dict[str, Any]] = mapped_column(JSON)


class LiquidityCheckRow(Base):
    """Every liquidity-gate evaluation: probes (hypothetical sizes, analysis only),
    decisions and manual checks. Always on an observed live book."""

    __tablename__ = "liquidity_checks"
    __table_args__ = (Index("ix_liq_symbol_ts", "symbol", "ts_ms"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts_ms: Mapped[int] = mapped_column(BigInteger)
    symbol: Mapped[str] = mapped_column(String(32))
    purpose: Mapped[str] = mapped_column(String(16))  # probe | event | decision | manual
    quote_notional: Mapped[float] = mapped_column(Float)
    ok: Mapped[bool] = mapped_column(Boolean)
    reasons: Mapped[list[Any]] = mapped_column(JSON)
    book_source: Mapped[str | None] = mapped_column(String(32))
    book_age_ms: Mapped[int | None] = mapped_column(BigInteger)
    book_update_id: Mapped[int | None] = mapped_column(BigInteger)
    spread_bps: Mapped[float | None] = mapped_column(Float)
    entry_book_cost_bps: Mapped[float | None] = mapped_column(Float)
    exit_book_cost_bps: Mapped[float | None] = mapped_column(Float)
    round_trip_cost_bps: Mapped[float | None] = mapped_column(Float)
    checks: Mapped[dict[str, Any]] = mapped_column(JSON)
    cost: Mapped[dict[str, Any] | None] = mapped_column(JSON)


# ------------------------------------------------------------------ models & strategy


class StrategyConfigRow(Base):
    __tablename__ = "strategy_configs"
    __table_args__ = (UniqueConstraint("config_hash", name="uq_strategy_hash"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(32))
    config_hash: Mapped[str] = mapped_column(String(64))
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at_ms: Mapped[int] = mapped_column(BigInteger)


class ModelVersionRow(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("name", "version", name="uq_model_version"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    version: Mapped[str] = mapped_column(String(32))
    algorithm: Mapped[str] = mapped_column(String(64))
    target: Mapped[str] = mapped_column(String(64))
    feature_set_hash: Mapped[str] = mapped_column(String(64))
    train_start_ms: Mapped[int] = mapped_column(BigInteger)
    train_end_ms: Mapped[int] = mapped_column(BigInteger)
    valid_start_ms: Mapped[int | None] = mapped_column(BigInteger)
    valid_end_ms: Mapped[int | None] = mapped_column(BigInteger)
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON)
    artifact_path: Mapped[str | None] = mapped_column(Text)
    artifact_sha256: Mapped[str | None] = mapped_column(String(64))
    # challenger | champion | retired | rejected
    status: Mapped[str] = mapped_column(String(16), default="challenger")
    created_at_ms: Mapped[int] = mapped_column(BigInteger)
    promoted_at_ms: Mapped[int | None] = mapped_column(BigInteger)


class ModelPerformanceRow(Base):
    __tablename__ = "model_performance"
    __table_args__ = (
        UniqueConstraint(
            "model_version_id", "dataset", "window_start_ms", "metric", name="uq_model_perf"
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    # train | validation | walk_forward | test | paper_forward
    dataset: Mapped[str] = mapped_column(String(32))
    window_start_ms: Mapped[int] = mapped_column(BigInteger)
    window_end_ms: Mapped[int] = mapped_column(BigInteger)
    metric: Mapped[str] = mapped_column(String(64))
    value: Mapped[float] = mapped_column(Float)
    computed_at_ms: Mapped[int] = mapped_column(BigInteger)


class HoldoutAccessRow(Base):
    """Ledger of every evaluation on the untouched test set (guards against peeking)."""

    __tablename__ = "holdout_access"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts_ms: Mapped[int] = mapped_column(BigInteger)
    experiment: Mapped[str] = mapped_column(String(128))
    model_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"))
    test_start_ms: Mapped[int] = mapped_column(BigInteger)
    test_end_ms: Mapped[int] = mapped_column(BigInteger)
    note: Mapped[str | None] = mapped_column(Text)


class PredictionRow(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("model_version_id", "symbol", "decision_ts_ms", name="uq_prediction"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    symbol: Mapped[str] = mapped_column(String(32))
    decision_ts_ms: Mapped[int] = mapped_column(BigInteger, index=True)
    horizon_bars: Mapped[int] = mapped_column(Integer)
    features: Mapped[dict[str, Any]] = mapped_column(JSON)
    prob_positive_net: Mapped[float | None] = mapped_column(Float)
    prob_tp_before_sl: Mapped[float | None] = mapped_column(Float)
    expected_net_return_bps: Mapped[float | None] = mapped_column(Float)
    expected_mae_bps: Mapped[float | None] = mapped_column(Float)
    expected_mfe_bps: Mapped[float | None] = mapped_column(Float)
    calibrated: Mapped[bool] = mapped_column(Boolean, default=False)
    # Filled in once the horizon has elapsed (feedback engine).
    realized_net_return_bps: Mapped[float | None] = mapped_column(Float)
    realized_tp_before_sl: Mapped[bool | None] = mapped_column(Boolean)
    realized_mae_bps: Mapped[float | None] = mapped_column(Float)
    realized_mfe_bps: Mapped[float | None] = mapped_column(Float)
    resolved_at_ms: Mapped[int | None] = mapped_column(BigInteger)


# ------------------------------------------------------------- decisions & execution


class DecisionRow(Base):
    """Every evaluation of the decision engine, including (especially) NO_TRADE."""

    __tablename__ = "decisions"
    __table_args__ = (
        UniqueConstraint("mode", "symbol", "strategy", "decision_ts_ms", name="uq_decision"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mode: Mapped[str] = mapped_column(String(16))
    symbol: Mapped[str] = mapped_column(String(32))
    strategy: Mapped[str] = mapped_column(String(64))
    strategy_config_id: Mapped[int | None] = mapped_column(ForeignKey("strategy_configs.id"))
    decision_ts_ms: Mapped[int] = mapped_column(BigInteger, index=True)
    action: Mapped[str] = mapped_column(String(16))
    regime: Mapped[str] = mapped_column(String(32))
    prediction_id: Mapped[int | None] = mapped_column(ForeignKey("predictions.id"))
    rejection_codes: Mapped[list[Any]] = mapped_column(JSON, default=list)
    supporting_signals: Mapped[list[Any]] = mapped_column(JSON, default=list)
    contradicting_signals: Mapped[list[Any]] = mapped_column(JSON, default=list)
    explanation: Mapped[str | None] = mapped_column(Text)
    est_cost_bps: Mapped[float | None] = mapped_column(Float)
    expected_net_return_bps: Mapped[float | None] = mapped_column(Float)
    data_quality: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    indicators: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class OrderRow(Base):
    __tablename__ = "orders"
    __table_args__ = (UniqueConstraint("client_order_id", name="uq_client_order_id"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    client_order_id: Mapped[str] = mapped_column(String(64))
    mode: Mapped[str] = mapped_column(String(16))
    decision_id: Mapped[int | None] = mapped_column(ForeignKey("decisions.id"))
    trade_uid: Mapped[str | None] = mapped_column(String(64), index=True)
    symbol: Mapped[str] = mapped_column(String(32))
    side: Mapped[str] = mapped_column(String(8))
    order_type: Mapped[str] = mapped_column(String(16))
    purpose: Mapped[str] = mapped_column(String(16))  # entry | stop | take_profit | exit
    price: Mapped[float | None] = mapped_column(Float)
    quantity: Mapped[float] = mapped_column(Float)
    status: Mapped[str] = mapped_column(String(24))
    filled_quantity: Mapped[float] = mapped_column(Float, default=0.0)
    avg_fill_price: Mapped[float | None] = mapped_column(Float)
    fees_quote: Mapped[float] = mapped_column(Float, default=0.0)
    reject_reason: Mapped[str | None] = mapped_column(Text)
    submitted_at_ms: Mapped[int] = mapped_column(BigInteger)
    updated_at_ms: Mapped[int] = mapped_column(BigInteger)


class FillRow(Base):
    __tablename__ = "fills"
    __table_args__ = (UniqueConstraint("order_id", "fill_seq", name="uq_fill"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    order_id: Mapped[int] = mapped_column(ForeignKey("orders.id"))
    fill_seq: Mapped[int] = mapped_column(Integer)
    ts_ms: Mapped[int] = mapped_column(BigInteger)
    price: Mapped[float] = mapped_column(Float)
    quantity: Mapped[float] = mapped_column(Float)
    fee_quote: Mapped[float] = mapped_column(Float)
    liquidity_role: Mapped[str] = mapped_column(String(8))
    # Versus the reference price at decision time.
    slippage_bps: Mapped[float] = mapped_column(Float)


class TradeRow(Base):
    """Round-trip trade ledger: one row per position from entry to final exit."""

    __tablename__ = "trades"
    __table_args__ = (UniqueConstraint("trade_uid", name="uq_trade_uid"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    trade_uid: Mapped[str] = mapped_column(String(64))
    mode: Mapped[str] = mapped_column(String(16))
    symbol: Mapped[str] = mapped_column(String(32))
    strategy: Mapped[str] = mapped_column(String(64))
    strategy_config_id: Mapped[int | None] = mapped_column(ForeignKey("strategy_configs.id"))
    model_version_id: Mapped[int | None] = mapped_column(ForeignKey("model_versions.id"))
    decision_id: Mapped[int | None] = mapped_column(ForeignKey("decisions.id"))
    regime: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))  # open | closed
    entry_ts_ms: Mapped[int] = mapped_column(BigInteger)
    exit_ts_ms: Mapped[int | None] = mapped_column(BigInteger)
    entry_price: Mapped[float] = mapped_column(Float)
    exit_price: Mapped[float | None] = mapped_column(Float)
    quantity: Mapped[float] = mapped_column(Float)
    stop_loss: Mapped[float] = mapped_column(Float)
    take_profit: Mapped[float | None] = mapped_column(Float)
    planned_risk_quote: Mapped[float] = mapped_column(Float)
    entry_indicators: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    prediction: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    outcome: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    fees_quote: Mapped[float] = mapped_column(Float, default=0.0)
    slippage_quote: Mapped[float] = mapped_column(Float, default=0.0)
    gross_pnl_quote: Mapped[float | None] = mapped_column(Float)
    net_pnl_quote: Mapped[float | None] = mapped_column(Float)
    r_multiple: Mapped[float | None] = mapped_column(Float)
    exit_reason: Mapped[str | None] = mapped_column(String(32))


# ------------------------------------------------------------------ account & risk


class AccountBalanceRow(Base):
    __tablename__ = "account_balances"
    __table_args__ = (UniqueConstraint("mode", "ts_ms", name="uq_balance"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mode: Mapped[str] = mapped_column(String(16))
    ts_ms: Mapped[int] = mapped_column(BigInteger)
    cash_quote: Mapped[float] = mapped_column(Float)
    position_qty: Mapped[float] = mapped_column(Float)
    position_value_quote: Mapped[float] = mapped_column(Float)
    equity_quote: Mapped[float] = mapped_column(Float)
    fx_rate: Mapped[float] = mapped_column(Float)
    equity_account_ccy: Mapped[float] = mapped_column(Float)


class DailyPerformanceRow(Base):
    __tablename__ = "daily_performance"
    __table_args__ = (UniqueConstraint("mode", "date", name="uq_daily"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    mode: Mapped[str] = mapped_column(String(16))
    date: Mapped[str] = mapped_column(String(10))  # UTC YYYY-MM-DD
    start_equity_quote: Mapped[float] = mapped_column(Float)
    end_equity_quote: Mapped[float] = mapped_column(Float)
    net_pnl_quote: Mapped[float] = mapped_column(Float)
    fees_quote: Mapped[float] = mapped_column(Float)
    trades: Mapped[int] = mapped_column(Integer)
    wins: Mapped[int] = mapped_column(Integer)
    losses: Mapped[int] = mapped_column(Integer)
    max_drawdown_pct: Mapped[float] = mapped_column(Float)


class RiskEventRow(Base):
    __tablename__ = "risk_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ts_ms: Mapped[int] = mapped_column(BigInteger, index=True)
    event_type: Mapped[str] = mapped_column(String(32))
    severity: Mapped[str] = mapped_column(String(16))
    trading_halted: Mapped[bool] = mapped_column(Boolean)
    message: Mapped[str] = mapped_column(Text)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class SystemStateRow(Base):
    """Small key/value store for restart safety (cursors, last processed bar, ...)."""

    __tablename__ = "system_state"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[dict[str, Any]] = mapped_column(JSON)
    updated_at_ms: Mapped[int] = mapped_column(BigInteger)
