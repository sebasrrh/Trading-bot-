from __future__ import annotations

import pytest
from sqlalchemy import Engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe, utc_now_ms
from cryptoquant.core.types import Candle, RiskEventType, Severity
from cryptoquant.db.models import OrderRow
from cryptoquant.db.repository import (
    count_candles,
    get_state,
    insert_candles,
    record_risk_event,
    set_state,
)
from cryptoquant.db.session import (
    create_db_engine,
    init_db,
    make_session_factory,
    session_scope,
)

T0 = 1_767_607_200_000
EXPECTED_TABLES = {
    "candles",
    "trade_flow_bars",
    "orderbook_snapshots",
    "market_metadata",
    "derivatives_metrics",
    "macro_observations",
    "news_events",
    "data_quality_events",
    "strategy_configs",
    "model_versions",
    "model_performance",
    "holdout_access",
    "predictions",
    "decisions",
    "orders",
    "fills",
    "trades",
    "account_balances",
    "daily_performance",
    "risk_events",
    "system_state",
}


@pytest.fixture
def engine(cfg: AppConfig) -> Engine:
    eng = create_db_engine(cfg.database.url)
    init_db(eng)
    return eng


@pytest.fixture
def factory(engine: Engine) -> sessionmaker[Session]:
    return make_session_factory(engine)


def candles(n: int) -> list[Candle]:
    return [
        Candle(
            "binance",
            "BTC/USDT",
            Timeframe.M15,
            T0 + i * Timeframe.M15.ms,
            100.0,
            101.0,
            99.0,
            100.5,
            3.0,
        )
        for i in range(n)
    ]


def test_all_tables_created(engine: Engine) -> None:
    assert set(inspect(engine).get_table_names()) >= EXPECTED_TABLES


def test_sqlite_pragmas(engine: Engine) -> None:
    with engine.connect() as conn:
        assert conn.exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        assert conn.exec_driver_sql("PRAGMA journal_mode").scalar() == "wal"


def test_init_db_idempotent(engine: Engine) -> None:
    init_db(engine)
    init_db(engine)


def test_candle_insert_is_idempotent(factory: sessionmaker[Session]) -> None:
    with session_scope(factory) as s:
        assert insert_candles(s, candles(5)) == 5
    with session_scope(factory) as s:
        assert insert_candles(s, candles(8)) == 3  # only the 3 new ones
        assert count_candles(s, "BTC/USDT", Timeframe.M15) == 8


def test_duplicate_client_order_id_rejected(factory: sessionmaker[Session]) -> None:
    def order() -> OrderRow:
        now = utc_now_ms()
        return OrderRow(
            client_order_id="cq-abc",
            mode="paper",
            symbol="BTC/USDT",
            side="buy",
            order_type="market",
            purpose="entry",
            quantity=0.0001,
            status="new",
            submitted_at_ms=now,
            updated_at_ms=now,
        )

    with session_scope(factory) as s:
        s.add(order())
    with pytest.raises(IntegrityError), session_scope(factory) as s:
        s.add(order())


def test_session_scope_rolls_back(factory: sessionmaker[Session]) -> None:
    with pytest.raises(RuntimeError), session_scope(factory) as s:
        insert_candles(s, candles(2))
        raise RuntimeError("boom")
    with session_scope(factory) as s:
        assert count_candles(s, "BTC/USDT", Timeframe.M15) == 0


def test_state_survives_new_engine(cfg: AppConfig, factory: sessionmaker[Session]) -> None:
    with session_scope(factory) as s:
        set_state(s, "cursor", {"open_time_ms": T0})
        record_risk_event(
            s, RiskEventType.CIRCUIT_BREAKER, Severity.CRITICAL, "test", trading_halted=True
        )
    # Simulated restart: fresh engine on the same file.
    fresh = make_session_factory(create_db_engine(cfg.database.url))
    with session_scope(fresh) as s:
        assert get_state(s, "cursor") == {"open_time_ms": T0}
        set_state(s, "cursor", {"open_time_ms": T0 + 1})
    with session_scope(fresh) as s:
        assert get_state(s, "cursor") == {"open_time_ms": T0 + 1}
        assert get_state(s, "missing") is None
