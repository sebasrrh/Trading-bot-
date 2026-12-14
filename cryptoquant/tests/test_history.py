from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker
from tests.fakes import FakeExchange, FakeHttp, kline_row, make_zip

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.data.archive import BinanceArchive, monthly_klines
from cryptoquant.data.binance import PublicMarketDataClient
from cryptoquant.data.history import Gap, HistoryManager, find_gaps
from cryptoquant.data.parsing import parse_kline_row
from cryptoquant.data.retry import RetryPolicy
from cryptoquant.db.models import DataQualityEventRow
from cryptoquant.db.repository import candle_open_times, set_state, write_candles
from cryptoquant.db.session import create_db_engine, init_db, make_session_factory, session_scope

H = Timeframe.H1.ms
T0 = 1_733_011_200_000  # 2024-12-01T00:00Z


def test_find_gaps() -> None:
    have = [T0, T0 + H, T0 + 4 * H, T0 + 5 * H]
    gaps = find_gaps(have, T0, T0 + 7 * H, Timeframe.H1)
    assert gaps == [
        Gap(T0 + 2 * H, T0 + 3 * H, Timeframe.H1),
        Gap(T0 + 6 * H, T0 + 7 * H, Timeframe.H1),
    ]
    assert gaps[0].missing_bars == 2
    assert find_gaps([], T0, T0 + H, Timeframe.H1) == [Gap(T0, T0 + H, Timeframe.H1)]
    assert find_gaps([T0, T0 + H], T0 + 1, T0 + H, Timeframe.H1) == []


def setup(
    cfg: AppConfig,
    now: int,
    missing: set[int] | None = None,
    archive: BinanceArchive | None = None,
    listing_ms: int = 0,
) -> tuple[HistoryManager, sessionmaker[Session], FakeExchange]:
    engine = create_db_engine(cfg.database.url)
    init_db(engine)
    factory = make_session_factory(engine)
    ex = FakeExchange(now, missing, listing_ms)
    client = PublicMarketDataClient(cfg, exchange=ex, sleep=lambda s: None)
    return HistoryManager(cfg, factory, client, archive, clock=lambda: now), factory, ex


def test_rest_backfill_and_confirmed_exchange_gap(cfg: AppConfig) -> None:
    now = T0 + 100 * H + 10_000
    outage = {T0 + 50 * H, T0 + 51 * H}
    hist, factory, ex = setup(cfg, now, outage)
    rep = hist.backfill(Timeframe.H1, T0, use_archive=False)
    assert rep.candles_inserted == 98  # 100 closed bars minus the 2-bar outage
    assert [(g.start_ms, g.end_ms) for g in rep.gaps_after] == [(T0 + 50 * H, T0 + 51 * H)]
    assert [(g.start_ms, g.end_ms) for g in hist.confirmed_gaps(Timeframe.H1)] == [
        (T0 + 50 * H, T0 + 51 * H)
    ]
    with session_scope(factory) as s:
        events = s.execute(select(DataQualityEventRow.issue)).scalars().all()
    assert "exchange_gap" in events
    # Second run: nothing new, confirmed gap is not re-fetched endlessly.
    n_calls = len(ex.calls)
    rep2 = hist.backfill(Timeframe.H1, T0, use_archive=False)
    assert rep2.candles_inserted == 0
    assert len(ex.calls) - n_calls <= 2


def test_archive_first_then_rest(cfg: AppConfig, tmp_path: Path) -> None:
    f = monthly_klines("BTCUSDT", Timeframe.H1, 2024, 12)
    rows = [kline_row(T0 + i * H, Timeframe.H1) for i in range(31 * 24)]
    blob, checksum = make_zip(f.filename, rows)
    http = FakeHttp({f.filename: blob, f.filename + ".CHECKSUM": checksum.encode()})
    arc = BinanceArchive(
        "https://x", tmp_path / "arc", policy=RetryPolicy(0, 0.01, 0.01), session=http
    )  # type: ignore[arg-type]
    now = T0 + (31 * 24 + 10) * H + 5_000  # 2025-01-01T10:00Z
    hist, factory, ex = setup(cfg, now, archive=arc)
    rep = hist.backfill(Timeframe.H1, T0)
    assert rep.archive_files == 1
    assert rep.candles_inserted == 31 * 24 + 10
    # January: no monthly (current month) and no daily before today -> REST.
    assert any(k == "klines" for k, _ in ex.calls)
    with session_scope(factory) as s:
        assert len(candle_open_times(s, "BTC/USDT", Timeframe.H1, T0, now)) == 31 * 24 + 10


def test_resample_consistency(cfg: AppConfig) -> None:
    now = T0 + 10 * H
    hist, factory, _ = setup(cfg, now)
    q = Timeframe.M15
    fines = [
        parse_kline_row(
            kline_row(T0 + i * q.ms, q, 100 + i), exchange="binance", symbol="BTC/USDT", timeframe=q
        )
        for i in range(8)
    ]

    # Correct 1h candles built from the 15m ones, then one corrupted.
    def coarse(i: int, close_shift: float = 0.0) -> list[object]:
        part = fines[4 * i : 4 * i + 4]
        return [
            T0 + i * H,
            part[0].open,
            max(p.high for p in part),
            min(p.low for p in part),
            part[-1].close + close_shift,
            sum(p.volume for p in part),
            T0 + (i + 1) * H - 1,
            1,
            1,
            0.1,
            0.1,
            0,
        ]

    coarses = [
        parse_kline_row(coarse(0), exchange="binance", symbol="BTC/USDT", timeframe=Timeframe.H1),
        parse_kline_row(
            coarse(1, -0.25), exchange="binance", symbol="BTC/USDT", timeframe=Timeframe.H1
        ),
    ]
    with session_scope(factory) as s:
        write_candles(s, fines)
        write_candles(s, coarses)
    res = hist.check_resample_consistency(q, Timeframe.H1, T0, T0 + 2 * H)
    assert res["compared"] == 2 and res["mismatched"] == 1


def test_time_before_listing_is_not_a_gap(cfg: AppConfig) -> None:
    now = T0 + 20 * H + 10_000
    hist, factory, _ = setup(cfg, now, listing_ms=T0 + 10 * H)
    with session_scope(factory) as s:  # stale state from an older run
        set_state(s, "confirmed_gaps:BTC/USDT:1h", {"gaps": [[T0, T0 + 9 * H]]})
    rep = hist.backfill(Timeframe.H1, T0, use_archive=False)
    assert rep.start_ms == T0 + 10 * H
    assert rep.candles_inserted == 10
    assert rep.gaps_after == []
    assert hist.confirmed_gaps(Timeframe.H1) == []
