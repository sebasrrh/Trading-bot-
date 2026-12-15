"""Schema v2 migration, snapshot/check persistence and collector book handling."""

from __future__ import annotations

import asyncio
import json

import pytest
from sqlalchemy import inspect, select, text
from tests.fakes import FakeExchange

from cryptoquant.config import AppConfig
from cryptoquant.data.binance import PublicMarketDataClient
from cryptoquant.data.collector import LiveCollector
from cryptoquant.data.history import HistoryManager
from cryptoquant.data.parsing import BookLevel, OrderBookSnapshot
from cryptoquant.data.stream import DepthDiffEvent
from cryptoquant.db.models import (
    SCHEMA_VERSION,
    Base,
    DataQualityEventRow,
    LiquidityCheckRow,
    OrderBookSnapshotRow,
    SystemStateRow,
)
from cryptoquant.db.repository import write_orderbook_snapshot
from cryptoquant.db.session import create_db_engine, init_db, make_session_factory, session_scope
from cryptoquant.microstructure.book import BookView
from cryptoquant.microstructure.gate import LiquidityReason
from cryptoquant.microstructure.local_book import BookState

T0 = 1_796_083_200_000


def test_migration_from_v1(cfg: AppConfig) -> None:
    engine = create_db_engine(cfg.database.url)
    tables = [
        t
        for name, t in Base.metadata.tables.items()
        if name not in ("orderbook_snapshots", "liquidity_checks")
    ]
    Base.metadata.create_all(engine, tables=tables)
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE orderbook_snapshots (id INTEGER PRIMARY KEY, exchange VARCHAR(32), "
                "symbol VARCHAR(32), exchange_ts_ms BIGINT, local_ts_ms BIGINT, "
                "last_update_id BIGINT, best_bid FLOAT, best_ask FLOAT, spread_bps FLOAT, "
                "bid_depth_quote FLOAT, ask_depth_quote FLOAT, imbalance FLOAT, bids JSON, "
                "asks JSON, CONSTRAINT uq_ob_snapshot UNIQUE (exchange, symbol, local_ts_ms))"
            )
        )
        conn.execute(
            text(
                "INSERT INTO orderbook_snapshots (exchange, symbol, local_ts_ms, best_bid, "
                "best_ask, spread_bps, bids, asks) VALUES ('binance','BTC/USDT',1,1,2,1,'[]','[]')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO system_state (key, value, updated_at_ms) "
                "VALUES ('schema_version', '{\"version\": 1}', 0)"
            )
        )
    init_db(engine)
    cols = {c["name"] for c in inspect(engine).get_columns("orderbook_snapshots")}
    assert {"source", "bid_coverage_bps", "ask_coverage_bps", "metrics"} <= cols
    assert inspect(engine).has_table("liquidity_checks")
    factory = make_session_factory(engine)
    with session_scope(factory) as s:
        row = s.execute(select(OrderBookSnapshotRow)).scalar_one()
        assert row.source == "partial_stream"
        assert "lower bound" in json.dumps(row.metrics)
        assert s.get(SystemStateRow, "schema_version").value == {"version": SCHEMA_VERSION}  # type: ignore[union-attr]
    init_db(engine)  # idempotent


def test_unknown_newer_schema_is_refused(cfg: AppConfig) -> None:
    engine = create_db_engine(cfg.database.url)
    init_db(engine)
    with engine.begin() as conn:
        conn.execute(
            text("UPDATE system_state SET value = '{\"version\": 99}' WHERE key = 'schema_version'")
        )
    with pytest.raises(RuntimeError):
        init_db(engine)


def _snap(last_id: int, ts: int) -> OrderBookSnapshot:
    bids = tuple(BookLevel(50_000.0 - i, 0.5) for i in range(200))
    asks = tuple(BookLevel(50_001.0 + i, 0.5) for i in range(200))
    return OrderBookSnapshot("BTC/USDT", ts, last_id, bids, asks)


class BookExchange(FakeExchange):
    def __init__(self, now_ms: int) -> None:
        super().__init__(now_ms)
        self.depth_id = 100

    def publicGetDepth(self, params: dict[str, object]) -> dict[str, object]:  # noqa: N802
        s = _snap(self.depth_id, 0)
        return {
            "lastUpdateId": self.depth_id,
            "bids": [[str(b.price), str(b.qty)] for b in s.bids],
            "asks": [[str(a.price), str(a.qty)] for a in s.asks],
        }


def _collector(cfg: AppConfig) -> tuple[LiveCollector, object, BookExchange]:
    engine = create_db_engine(cfg.database.url)
    init_db(engine)
    factory = make_session_factory(engine)
    ex = BookExchange(T0)
    client = PublicMarketDataClient(cfg, exchange=ex, sleep=lambda s: None)
    hist = HistoryManager(cfg, factory, client, None, clock=lambda: T0)
    return LiveCollector(cfg, factory, client, hist), factory, ex


def test_snapshot_and_check_persistence(cfg: AppConfig) -> None:
    _, factory, _ = _collector(cfg)
    view = BookView.from_snapshot(_snap(5, 1_000))
    with session_scope(factory) as s:  # type: ignore[arg-type]
        rid = write_orderbook_snapshot(
            s,
            view,
            exchange="binance",
            band_bps=10.0,
            store_levels=50,
            metrics={"basis": "observed"},
        )
        dup = write_orderbook_snapshot(s, view, exchange="binance", band_bps=10.0, store_levels=50)
    assert rid is not None and dup is None
    with session_scope(factory) as s:  # type: ignore[arg-type]
        row = s.execute(select(OrderBookSnapshotRow)).scalar_one()
        assert row.source == "rest_snapshot" and len(row.bids) == 50
        assert row.bid_coverage_bps == pytest.approx(view.bid_coverage_bps)


def test_collector_syncs_book_and_probes(cfg: AppConfig) -> None:
    col, factory, _ = _collector(cfg)

    async def go() -> None:
        await col._on_connect(1)
        assert col.book.state is BookState.SYNCING
        await col._on_event(DepthDiffEvent(95, 101, T0, T0, ((50_000.0, 2.0),), ()))
        assert col._sync_task is not None
        await col._sync_task
        await col._on_event(DepthDiffEvent(102, 102, T0, T0, (), ((50_001.0, 0.25),)))

    asyncio.run(go())
    assert col.book.state is BookState.LIVE and col.book.update_id == 102
    view = col.current_view()
    assert view is not None and view.bids[0].qty == 2.0 and view.asks[0].qty == 0.25
    # Stream not connected in this test and no baseline yet: the gate must refuse.
    v = col.check_liquidity(25.0)
    assert not v.ok
    assert {LiquidityReason.STREAM_DISCONNECTED, LiquidityReason.NO_BASELINE} <= set(v.reasons)
    col.probe_liquidity()
    with session_scope(factory) as s:  # type: ignore[arg-type]
        rows = s.execute(select(LiquidityCheckRow)).scalars().all()
        assert len(rows) == len(cfg.liquidity.probe_notionals_quote)
        assert all(r.purpose == "probe" and not r.ok for r in rows)
        events = [e.issue for e in s.execute(select(DataQualityEventRow)).scalars()]
        assert "book_synced" in events

    # A reconnect discards the book: events sent during the outage are lost.
    asyncio.run(col._on_connect(2))
    assert col.book.state is BookState.SYNCING
    assert col.current_view() is None
    assert col.stats.reconnect_repairs == 1
    with session_scope(factory) as s:  # type: ignore[arg-type]
        ev = s.execute(
            select(LiquidityCheckRow).where(LiquidityCheckRow.purpose == "event")
        ).scalar_one()
        assert not ev.ok and "book_not_synced" in ev.reasons
        assert ev.checks["event"] == "reconnect #2"
