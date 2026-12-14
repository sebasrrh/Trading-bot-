from __future__ import annotations

from sqlalchemy.orm import Session

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.core.types import Candle
from cryptoquant.data.quality import assess
from cryptoquant.db.repository import set_state, write_candles
from cryptoquant.db.session import create_db_engine, init_db

TF = Timeframe.H4
T0 = 1_733_011_200_000
NEED = 400


def candles(n: int, skip: set[int] = frozenset()) -> list[Candle]:  # type: ignore[assignment]
    return [
        Candle("binance", "BTC/USDT", TF, T0 + i * TF.ms, 100, 101, 99, 100.5, 1)
        for i in range(n)
        if i not in skip
    ]


def run(cfg: AppConfig, cs: list[Candle], now_bars: float, **kw: object):  # type: ignore[no-untyped-def]
    engine = create_db_engine(cfg.database.url)
    init_db(engine)
    with Session(engine) as s, s.begin():
        write_candles(s, cs)
        if "confirm" in kw:
            a, b = kw.pop("confirm")  # type: ignore[misc]
            set_state(s, f"confirmed_gaps:BTC/USDT:{TF.value}", {"gaps": [[a, b]]})
        now = T0 + int(now_bars * TF.ms) + 5_000
        return assess(s, cfg, now, timeframes=(TF,), **kw)  # type: ignore[arg-type]


def test_fresh_complete_ok(cfg: AppConfig) -> None:
    rep = run(cfg, candles(NEED), NEED)
    assert rep.ok, rep.reasons


def test_missing_latest_bar_is_stale(cfg: AppConfig) -> None:
    rep = run(cfg, candles(NEED), NEED + 1)
    assert "data_stale" in rep.rejection_codes


def test_insufficient_history(cfg: AppConfig) -> None:
    rep = run(cfg, candles(100), 100)
    assert "insufficient_history" in rep.rejection_codes


def test_unexplained_gap_blocks_confirmed_small_gap_allowed(cfg: AppConfig) -> None:
    cs = candles(NEED + 2, skip={300, 301})
    rep = run(cfg, cs, NEED + 2)
    assert "data_incomplete" in rep.rejection_codes
    rep = run(cfg, cs, NEED + 2, confirm=(T0 + 300 * TF.ms, T0 + 301 * TF.ms))
    assert rep.ok, rep.reasons  # 2 confirmed bars <= 1% of 400
    assert rep.timeframes[0].confirmed_gap_bars == 2


def test_clock_skew_beyond_uncertainty(cfg: AppConfig) -> None:
    assert run(cfg, candles(NEED), NEED, clock_offset_ms=1500, clock_uncertainty_ms=800).ok
    rep = run(cfg, candles(NEED), NEED, clock_offset_ms=2500, clock_uncertainty_ms=100)
    assert "clock_skew" in rep.rejection_codes


def test_orderbook_required(cfg: AppConfig) -> None:
    rep = run(cfg, candles(NEED), NEED, require_orderbook=True)
    assert not rep.ok
