"""Idempotent write helpers shared by components.

Only generic helpers live here; each component owns its specific queries.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import Session

from cryptoquant.core.timeutils import Timeframe, utc_now_ms
from cryptoquant.core.types import Candle, RiskEventType, Severity
from cryptoquant.db.models import (
    CandleRow,
    DataQualityEventRow,
    LiquidityCheckRow,
    MarketMetadataRow,
    OrderBookSnapshotRow,
    RiskEventRow,
    SystemStateRow,
    TradeFlowBarRow,
)

if TYPE_CHECKING:
    from cryptoquant.data.flow import FlowBar
    from cryptoquant.data.parsing import MarketMetadata
    from cryptoquant.microstructure.book import BookView
    from cryptoquant.microstructure.gate import LiquidityVerdict


def _insert_for(session: Session) -> Any:
    name = session.get_bind().dialect.name
    if name == "sqlite":
        return sqlite_insert
    if name == "postgresql":
        return pg_insert
    raise NotImplementedError(f"unsupported dialect {name}")


_CANDLE_KEY = ["exchange", "symbol", "timeframe", "open_time_ms"]
_CHUNK = 2000
# Fields compared to detect a candle that changed after we stored it.
_REVISION_FIELDS = ("open", "high", "low", "close", "volume", "trade_count")


@dataclass(frozen=True, slots=True)
class CandleWriteResult:
    received: int
    inserted: int
    duplicates_in_batch: int
    revisions: int


def _candle_dict(c: Candle, source: str, now: int) -> dict[str, Any]:
    return {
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


def _differs(a: float | int | None, b: float | int | None) -> bool:
    if a is None or b is None:
        return a is not b
    return not math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-12)


def write_candles(
    session: Session, candles: Iterable[Candle], source: str = "rest"
) -> CandleWriteResult:
    """Insert finalized candles idempotently.

    * Duplicates inside the batch are dropped (first wins) and counted.
    * Candles already stored are not overwritten. If a re-delivered candle DIFFERS from
      the stored one, a ``candle_revision`` data-quality event is recorded: the stored
      value is what any earlier decision saw, so it is kept for reproducibility.
    """
    now = utc_now_ms()
    batch: dict[tuple[str, str, str, int], Candle] = {}
    received = 0
    for c in candles:
        received += 1
        batch.setdefault((c.exchange, c.symbol, c.timeframe.value, c.open_time_ms), c)
    if not batch:
        return CandleWriteResult(received, 0, 0, 0)

    revisions = 0
    groups: dict[tuple[str, str, str], list[Candle]] = {}
    for (ex, sym, tf, _), c in batch.items():
        groups.setdefault((ex, sym, tf), []).append(c)
    new_rows: list[dict[str, Any]] = []
    for (ex, sym, tf), cs in groups.items():
        lo = min(c.open_time_ms for c in cs)
        hi = max(c.open_time_ms for c in cs)
        existing = {
            r.open_time_ms: r
            for r in session.execute(
                select(CandleRow).where(
                    CandleRow.exchange == ex,
                    CandleRow.symbol == sym,
                    CandleRow.timeframe == tf,
                    CandleRow.open_time_ms.between(lo, hi),
                )
            ).scalars()
        }
        for c in cs:
            old = existing.get(c.open_time_ms)
            if old is None:
                new_rows.append(_candle_dict(c, source, now))
                continue
            changed = [f for f in _REVISION_FIELDS if _differs(getattr(old, f), getattr(c, f))]
            if changed:
                revisions += 1
                record_data_quality_event(
                    session,
                    "candle_revision",
                    source=source,
                    symbol=sym,
                    timeframe=tf,
                    details={
                        "open_time_ms": c.open_time_ms,
                        "fields": changed,
                        "stored": {f: getattr(old, f) for f in changed},
                        "received": {f: getattr(c, f) for f in changed},
                    },
                )
    inserted = 0
    insert = _insert_for(session)
    for i in range(0, len(new_rows), _CHUNK):
        chunk = new_rows[i : i + _CHUNK]
        stmt = insert(CandleRow).on_conflict_do_nothing(index_elements=_CANDLE_KEY)
        # Core execution on the session's connection (same transaction) exposes an
        # exact rowcount for executemany; ON CONFLICT DO NOTHING rows count as 0.
        result = session.connection().execute(stmt, chunk)
        inserted += max(result.rowcount, 0)
    return CandleWriteResult(received, inserted, received - len(batch), revisions)


def insert_candles(session: Session, candles: Iterable[Candle], source: str = "rest") -> int:
    """Backwards-compatible wrapper returning only the number of rows inserted."""
    return write_candles(session, candles, source).inserted


def candle_open_times(
    session: Session, symbol: str, timeframe: Timeframe, start_ms: int, end_ms: int
) -> list[int]:
    stmt = (
        select(CandleRow.open_time_ms)
        .where(
            CandleRow.symbol == symbol,
            CandleRow.timeframe == timeframe.value,
            CandleRow.open_time_ms.between(start_ms, end_ms),
        )
        .order_by(CandleRow.open_time_ms)
    )
    return [int(x) for x in session.execute(stmt).scalars()]


def candle_bounds(session: Session, symbol: str, timeframe: Timeframe) -> tuple[int, int] | None:
    stmt = select(func.min(CandleRow.open_time_ms), func.max(CandleRow.open_time_ms)).where(
        CandleRow.symbol == symbol, CandleRow.timeframe == timeframe.value
    )
    lo, hi = session.execute(stmt).one()
    return None if lo is None else (int(lo), int(hi))


def load_candles(
    session: Session, symbol: str, timeframe: Timeframe, start_ms: int, end_ms: int
) -> list[CandleRow]:
    stmt = (
        select(CandleRow)
        .where(
            CandleRow.symbol == symbol,
            CandleRow.timeframe == timeframe.value,
            CandleRow.open_time_ms.between(start_ms, end_ms),
        )
        .order_by(CandleRow.open_time_ms)
    )
    return list(session.execute(stmt).scalars())


def record_data_quality_event(
    session: Session,
    issue: str,
    *,
    source: str,
    symbol: str | None = None,
    timeframe: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    session.add(
        DataQualityEventRow(
            ts_ms=utc_now_ms(),
            source=source,
            symbol=symbol,
            timeframe=timeframe,
            issue=issue,
            details=details or {},
        )
    )


def write_flow_bars(
    session: Session, bars: Iterable[FlowBar], *, exchange: str, symbol: str, interval: str
) -> int:
    """Upsert flow bars. A complete bar replaces an incomplete one, never the reverse."""
    insert = _insert_for(session)
    n = 0
    for b in bars:
        values = {
            "exchange": exchange,
            "symbol": symbol,
            "interval": interval,
            "bucket_start_ms": b.bucket_start_ms,
            "taker_buy_base": b.taker_buy_base,
            "taker_sell_base": b.taker_sell_base,
            "taker_buy_quote": b.taker_buy_quote,
            "taker_sell_quote": b.taker_sell_quote,
            "trade_count": b.trade_count,
            "first_trade_id": b.first_agg_id,
            "last_trade_id": b.last_agg_id,
            "complete": b.complete,
        }
        stmt = insert(TradeFlowBarRow).values(**values)
        update = {
            k: stmt.excluded[k]
            for k in values
            if k not in ("exchange", "symbol", "interval", "bucket_start_ms")
        }
        stmt = stmt.on_conflict_do_update(
            index_elements=["exchange", "symbol", "interval", "bucket_start_ms"],
            set_=update,
            where=TradeFlowBarRow.complete.is_(False),
        )
        n += max(session.execute(stmt).rowcount or 0, 0)  # type: ignore[attr-defined]
    return n


def write_orderbook_snapshot(
    session: Session,
    view: BookView,
    *,
    exchange: str,
    band_bps: float,
    store_levels: int,
    metrics: dict[str, Any] | None = None,
) -> int | None:
    """Persist an observed book (top ``store_levels`` per side) with its provenance.

    Band depth and imbalance are computed from the full view; ``bid/ask_coverage_bps``
    record how far that view was complete. Returns the row id (None if a snapshot with
    the same local timestamp already exists).
    """
    bid_d, ask_d = view.depth_within(band_bps)
    b = sum(lv.qty for lv in view.bids[:10])
    a = sum(lv.qty for lv in view.asks[:10])
    stmt = (
        _insert_for(session)(OrderBookSnapshotRow)
        .values(
            exchange=exchange,
            symbol=view.symbol,
            exchange_ts_ms=view.exchange_ts_ms,
            local_ts_ms=view.local_ts_ms,
            last_update_id=view.update_id,
            best_bid=view.best_bid,
            best_ask=view.best_ask,
            spread_bps=view.spread_bps,
            bid_depth_quote=bid_d,
            ask_depth_quote=ask_d,
            imbalance=(b - a) / (b + a),
            bids=[[lv.price, lv.qty] for lv in view.bids[:store_levels]],
            asks=[[lv.price, lv.qty] for lv in view.asks[:store_levels]],
            source=view.source.value,
            bid_coverage_bps=view.bid_coverage_bps,
            ask_coverage_bps=view.ask_coverage_bps,
            metrics=metrics,
        )
        .on_conflict_do_nothing(index_elements=["exchange", "symbol", "local_ts_ms"])
        .returning(OrderBookSnapshotRow.id)
    )
    return session.execute(stmt).scalar_one_or_none()


def write_liquidity_check(
    session: Session,
    verdict: LiquidityVerdict,
    *,
    symbol: str,
    purpose: str,
    book_update_id: int | None = None,
) -> None:
    session.add(
        LiquidityCheckRow(
            ts_ms=verdict.evaluated_at_ms,
            symbol=symbol,
            purpose=purpose,
            quote_notional=verdict.quote_notional,
            ok=verdict.ok,
            reasons=[r.value for r in verdict.reasons],
            book_source=verdict.book_source,
            book_age_ms=verdict.book_age_ms,
            book_update_id=book_update_id,
            spread_bps=verdict.checks.get("spread_bps"),
            entry_book_cost_bps=verdict.entry.book_cost_bps if verdict.entry else None,
            exit_book_cost_bps=verdict.exit.book_cost_bps if verdict.exit else None,
            round_trip_cost_bps=verdict.cost.total_bps if verdict.cost else None,
            checks=_jsonable(verdict.checks),
            cost=verdict.cost.as_dict() if verdict.cost else None,
        )
    )


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_market_metadata(
    session: Session,
    meta: MarketMetadata,
    *,
    exchange: str,
    symbol: str,
    maker_fee_bps: float | None,
    taker_fee_bps: float | None,
) -> None:
    session.add(
        MarketMetadataRow(
            exchange=exchange,
            symbol=symbol,
            fetched_at_ms=utc_now_ms(),
            status=meta.status,
            tick_size=meta.tick_size,
            step_size=meta.step_size,
            min_qty=meta.min_qty,
            max_qty=meta.max_qty,
            min_notional=meta.min_notional,
            max_notional=meta.max_notional,
            maker_fee_bps=maker_fee_bps,
            taker_fee_bps=taker_fee_bps,
            raw=meta.raw,
        )
    )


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
