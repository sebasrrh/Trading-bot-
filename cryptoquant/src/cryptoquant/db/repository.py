"""Idempotent write helpers shared by components.

Only generic helpers live here; each component owns its specific queries.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from cryptoquant.core.timeutils import Timeframe, utc_now_ms
from cryptoquant.core.types import Candle, RiskEventType, Severity
from cryptoquant.db.models import CandleRow, RiskEventRow, SystemStateRow


def _insert_for(session: Session) -> Any:
    name = session.get_bind().dialect.name
    if name == "sqlite":
        return sqlite_insert
    if name == "postgresql":
        return pg_insert
    raise NotImplementedError(f"unsupported dialect {name}")


def insert_candles(session: Session, candles: Iterable[Candle], source: str = "rest") -> int:
    """Insert finalized candles, ignoring ones already stored. Returns rows inserted.

    Conflicting re-deliveries are ignored here; detecting *changed* values for an
    already-stored candle is the data-quality checker's job (Phase 2).
    """
    now = utc_now_ms()
    rows = [
        {
            "exchange": c.exchange,
            "symbol": c.symbol,
            "timeframe": c.timeframe.value,
            "open_time_ms": c.open_time_ms,
            "open": c.open,
            "high": c.high,
            "low": c.low,
            "close": c.close,
            "volume": c.volume,
            "quote_volume": c.quote_volume,
            "trade_count": c.trade_count,
            "taker_buy_base_volume": c.taker_buy_base_volume,
            "taker_buy_quote_volume": c.taker_buy_quote_volume,
            "source": source,
            "ingested_at_ms": now,
        }
        for c in candles
    ]
    if not rows:
        return 0
    insert = _insert_for(session)
    inserted = 0
    # Row-wise statements give an exact inserted count on every backend.
    for row in rows:
        stmt = (
            insert(CandleRow)
            .values(**row)
            .on_conflict_do_nothing(
                index_elements=["exchange", "symbol", "timeframe", "open_time_ms"]
            )
        )
        inserted += session.execute(stmt).rowcount or 0  # type: ignore[attr-defined]
    return inserted


def count_candles(session: Session, symbol: str, timeframe: Timeframe) -> int:
    stmt = select(func.count()).where(
        CandleRow.symbol == symbol, CandleRow.timeframe == timeframe.value
    )
    return int(session.execute(stmt).scalar_one())


def record_risk_event(
    session: Session,
    event_type: RiskEventType,
    severity: Severity,
    message: str,
    *,
    trading_halted: bool,
    details: dict[str, Any] | None = None,
) -> RiskEventRow:
    row = RiskEventRow(
        ts_ms=utc_now_ms(),
        event_type=event_type.value,
        severity=severity.value,
        trading_halted=trading_halted,
        message=message,
        details=details or {},
    )
    session.add(row)
    return row


def get_state(session: Session, key: str) -> dict[str, Any] | None:
    row = session.get(SystemStateRow, key)
    return None if row is None else dict(row.value)


def set_state(session: Session, key: str, value: dict[str, Any]) -> None:
    row = session.get(SystemStateRow, key)
    if row is None:
        session.add(SystemStateRow(key=key, value=value, updated_at_ms=utc_now_ms()))
    else:
        row.value = value
        row.updated_at_ms = utc_now_ms()
