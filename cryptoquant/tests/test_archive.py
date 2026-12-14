from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from tests.fakes import FakeHttp, kline_row, make_zip

from cryptoquant.core.timeutils import Timeframe
from cryptoquant.data.archive import (
    BinanceArchive,
    ChecksumMismatchError,
    daily_agg_trades,
    monthly_klines,
)
from cryptoquant.data.retry import RetryPolicy

T0 = 1_733_011_200_000  # 2024-12-01


def archive(tmp_path: Path, files: dict[str, bytes]) -> tuple[BinanceArchive, FakeHttp]:
    http = FakeHttp(files)
    return BinanceArchive(
        "https://x", tmp_path, policy=RetryPolicy(0, 0.01, 0.01), session=http
    ), http  # type: ignore[arg-type]


def test_url_layout() -> None:
    f = monthly_klines("BTCUSDT", Timeframe.H4, 2024, 12)
    assert f.path() == "data/spot/monthly/klines/BTCUSDT/4h/BTCUSDT-4h-2024-12.zip"

    g = daily_agg_trades("BTCUSDT", date(2026, 12, 1))
    assert g.path() == "data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2026-12-01.zip"


def test_verified_download_parse_and_cache(tmp_path: Path) -> None:
    f = monthly_klines("BTCUSDT", Timeframe.H4, 2024, 12)
    rows = [kline_row(T0 + i * Timeframe.H4.ms, Timeframe.H4) for i in range(3)]
    bad = kline_row(T0 + 3 * Timeframe.H4.ms, Timeframe.H4)
    bad[2] = "1"  # high below open: must be rejected individually
    blob, checksum = make_zip(f.filename, [*rows, bad])
    arc, http = archive(tmp_path, {f.filename: blob, f.filename + ".CHECKSUM": checksum.encode()})
    out = arc.candles(f, exchange="binance", symbol="BTC/USDT")
    assert out is not None
    assert len(out.candles) == 3 and len(out.rejected) == 1
    n = len(http.requested)
    assert arc.candles(f, exchange="binance", symbol="BTC/USDT") is not None
    assert len(http.requested) == n  # served from verified cache


def test_checksum_mismatch_is_fatal(tmp_path: Path) -> None:
    f = monthly_klines("BTCUSDT", Timeframe.H4, 2024, 12)
    blob, _ = make_zip(f.filename, [kline_row(T0, Timeframe.H4)])
    arc, _ = archive(tmp_path, {f.filename: blob, f.filename + ".CHECKSUM": b"0" * 64})
    with pytest.raises(ChecksumMismatchError):
        arc.candles(f, exchange="binance", symbol="BTC/USDT")
    assert not (tmp_path / f.path()).exists()


def test_unpublished_file_returns_none(tmp_path: Path) -> None:
    arc, _ = archive(tmp_path, {})
    assert (
        arc.candles(
            monthly_klines("BTCUSDT", Timeframe.H4, 2099, 1), exchange="binance", symbol="BTC/USDT"
        )
        is None
    )
