from __future__ import annotations

import asyncio

from sqlalchemy import select
from tests.fakes import FakeExchange

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.core.types import Candle
from cryptoquant.data.binance import PublicMarketDataClient
from cryptoquant.data.collector import LiveCollector
from cryptoquant.data.history import HistoryManager
from cryptoquant.data.parsing import AggTrade
from cryptoquant.data.stream import ClosedCandleEvent
from cryptoquant.db.models import TradeFlowBarRow
from cryptoquant.db.repository import candle_open_times
from cryptoquant.db.session import create_db_engine, init_db, make_session_factory, session_scope

M = Timeframe.M1.ms
T0 = 1_796_083_200_000


def make(cfg: AppConfig, now: int) -> tuple[LiveCollector, object]:
    engine = create_db_engine(cfg.database.url)
    init_db(engine)
    factory = make_session_factory(engine)
    client = PublicMarketDataClient(cfg, exchange=FakeExchange(now), sleep=lambda s: None)
    hist = HistoryManager(cfg, factory, client, None, clock=lambda: now)
    return LiveCollector(cfg, factory, client, hist), factory


def candle(i: int) -> ClosedCandleEvent:
    c = Candle("binance", "BTC/USDT", Timeframe.M1, T0 + i * M, 100, 101, 99, 100.5, 1)
    return ClosedCandleEvent(c, T0 + (i + 1) * M)


def test_stream_candles_stored_and_gap_repaired(cfg: AppConfig) -> None:
    col, factory = make(cfg, T0 + 10 * M + 5_000)

    async def go() -> None:
        await col._on_event(candle(0))
        await col._on_event(candle(1))
        await col._on_event(candle(5))  # 2, 3, 4 skipped by the stream -> REST repair

    asyncio.run(go())
    with session_scope(factory) as s:  # type: ignore[arg-type]
        opens = candle_open_times(s, "BTC/USDT", Timeframe.M1, T0, T0 + 10 * M)
    assert opens == [T0 + i * M for i in range(6)]
    assert col.stats.closed_candles == {"1m": 3}


def test_flow_bars_written_from_stream(cfg: AppConfig) -> None:
    col, factory = make(cfg, T0 + 10 * M)

    async def go() -> None:
        for i, ts in enumerate([T0 + 30_000, T0 + M + 1, T0 + 2 * M + 1, T0 + 3 * M + 1]):
            await col._on_event(AggTrade(i + 1, 100.0, 1.0, i, i, ts, i % 2 == 0))

    asyncio.run(go())
    with session_scope(factory) as s:  # type: ignore[arg-type]
        rows = (
            s.execute(select(TradeFlowBarRow).order_by(TradeFlowBarRow.bucket_start_ms))
            .scalars()
            .all()
        )
        flags = [r.complete for r in rows]
    assert flags == [False, True, True]  # first minute joined mid-way: incomplete
