"""Parsers tested on REAL Binance payloads captured in tests/fixtures (2026-12-14)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pytest

from cryptoquant.core.errors import DataValidationError
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.data.parsing import (
    kline_close_time_anomaly,
    parse_agg_trade,
    parse_agg_trade_csv_row,
    parse_book_ticker,
    parse_closed_klines,
    parse_depth,
    parse_kline_row,
    parse_symbol_info,
    parse_ws_kline,
    to_ms,
)

FX = Path(__file__).parent / "fixtures"
KW: dict[str, Any] = {"exchange": "binance", "symbol": "BTC/USDT"}


def load(name: str) -> Any:
    return json.loads((FX / name).read_text())


def csv_rows(name: str) -> list[list[str]]:
    return list(csv.reader((FX / name).read_text().splitlines()))


def test_to_ms_handles_both_units() -> None:
    assert to_ms(1733011200000) == 1733011200000
    assert to_ms("1796083200000000") == 1796083200000
    with pytest.raises(DataValidationError):
        to_ms(1733011200)  # seconds: ambiguous, rejected


def test_rest_klines_drop_in_progress_candle() -> None:
    rows = load("rest_klines_15m.json")
    last_open = int(rows[-1][0])
    # "now" inside the last candle: it must be dropped.
    closed = parse_closed_klines(
        rows, **KW, timeframe=Timeframe.M15, now_ms=last_open + 60_000, grace_ms=3000
    )
    assert [c.open_time_ms for c in closed] == [int(r[0]) for r in rows[:-1]]
    c = closed[0]
    assert c.trade_count == rows[0][8]
    assert c.taker_buy_base_volume == float(rows[0][9])


def test_archive_ms_and_us_rows_parse_identically_shaped() -> None:
    ms = [
        parse_kline_row(r, **KW, timeframe=Timeframe.H4)
        for r in csv_rows("archive_klines_4h_2024-12_ms.csv")
    ]
    us = [
        parse_kline_row(r, **KW, timeframe=Timeframe.M15)
        for r in csv_rows("archive_klines_15m_2026-12-01_us.csv")
    ]
    assert ms[0].open_time_ms == 1733011200000  # 2024-12-01T00:00Z
    assert us[0].open_time_ms == 1796083200000  # 2026-12-01T00:00Z, from microseconds
    assert us[1].open_time_ms - us[0].open_time_ms == Timeframe.M15.ms


def test_legacy_close_time_quirk() -> None:
    # Real 2017-09-06 12:00 UTC 4h row: close = open + 4h (1 ms off convention).
    row = [
        "1504699200000",
        "4544.59",
        "4619.47",
        "4422.28",
        "4619.43",
        "261.596797",
        "1504713600000",
        "1185456.99647709",
        "2560",
        "130.0",
        "590000.0",
        "0",
    ]
    with pytest.raises(DataValidationError):
        parse_kline_row(row, **KW, timeframe=Timeframe.H4)
    c = parse_kline_row(row, **KW, timeframe=Timeframe.H4, close_time_tolerance_ms=1)
    assert c.open_time_ms == 1504699200000
    assert "off by 1 ms" in (kline_close_time_anomaly(row, Timeframe.H4) or "")
    row[6] = "1504713500000"
    with pytest.raises(DataValidationError):
        parse_kline_row(row, **KW, timeframe=Timeframe.H4, close_time_tolerance_ms=1)


def test_ws_kline_closed_and_open() -> None:
    msgs = load("ws_messages.json")
    open_k = json.loads(msgs["btcusdt@kline_1m_open"])["data"]
    closed_k = json.loads(msgs["btcusdt@kline_1m_closed"])["data"]
    assert parse_ws_kline(open_k, **KW) == (None, False)
    candle, closed = parse_ws_kline(closed_k, **KW)
    assert closed and candle is not None
    assert candle.open_time_ms == closed_k["k"]["t"]
    assert candle.taker_buy_base_volume == float(closed_k["k"]["V"])


def test_agg_trades_rest_ws_archive() -> None:
    rest = [parse_agg_trade(o) for o in load("rest_aggtrades.json")]
    assert [t.agg_id for t in rest] == sorted(t.agg_id for t in rest)
    ws = parse_agg_trade(json.loads(load("ws_messages.json")["btcusdt@aggTrade"])["data"])
    assert ws.taker_is_buyer is (not ws.buyer_is_maker)
    arch = [parse_agg_trade_csv_row(r) for r in csv_rows("archive_aggtrades_2026-12-01_us.csv")]
    assert arch[0].ts_ms == 1796083200090  # microseconds -> ms
    assert arch[0].buyer_is_maker is False  # "False" in CSV => taker was the buyer


def test_depth_and_book_ticker() -> None:
    ob = parse_depth(load("rest_depth.json"), symbol="BTC/USDT", local_ts_ms=1)
    assert ob.best_bid < ob.best_ask
    assert 0 <= ob.spread_bps < 1
    b, a = sum(lv.qty for lv in ob.bids[:3]), sum(lv.qty for lv in ob.asks[:3])
    assert ob.imbalance(3) == pytest.approx((b - a) / (b + a))
    ws = parse_depth(
        json.loads(load("ws_messages.json")["btcusdt@depth5@100ms"])["data"],
        symbol="BTC/USDT",
        local_ts_ms=1,
    )
    assert len(ws.bids) == 5
    bt = parse_book_ticker(load("rest_bookticker.json"), symbol="BTCUSDT", local_ts_ms=1)
    bt_ws = parse_book_ticker(
        json.loads(load("ws_messages.json")["btcusdt@bookTicker"])["data"],
        symbol="BTCUSDT",
        local_ts_ms=1,
    )
    assert bt.bid < bt.ask and bt_ws.update_id is not None


def test_depth_validation_rejects_bad_books() -> None:
    good = load("rest_depth.json")
    crossed = dict(good, asks=[[good["bids"][0][0], "1"]])
    with pytest.raises(DataValidationError):
        parse_depth(crossed, symbol="X", local_ts_ms=1)
    unsorted = dict(good, bids=list(reversed(good["bids"])))
    with pytest.raises(DataValidationError):
        parse_depth(unsorted, symbol="X", local_ts_ms=1)


def test_symbol_filters() -> None:
    meta = parse_symbol_info(load("rest_exchangeinfo.json")["symbols"][0])
    assert meta.is_trading
    assert meta.min_notional == 5.0
    assert meta.step_size == 1e-05
    assert meta.tick_size == 0.01
    # MARKET_LOT_SIZE minQty is 0 on Binance: "absent", not a real minimum.
    assert meta.market_max_qty is not None and meta.market_max_qty > 0


def test_outage_placeholder_excluded() -> None:
    # Real REST rows, 4h, 2017-09-06: a zero-length, zero-volume outage marker at 16:00.
    rows = [
        [
            1504699200000,
            "4544.59",
            "4619.47",
            "4422.28",
            "4619.43",
            "261.596797",
            1504713599999,
            "1185456.99647709",
            2560,
            "130.0",
            "590000.0",
            "0",
        ],
        [
            1504713600000,
            "4619.43",
            "4619.43",
            "4619.43",
            "4619.43",
            "0.00000000",
            1504713600000,
            "0.00000000",
            0,
            "0",
            "0",
            "0",
        ],
        [
            1504728000000,
            "4619.43",
            "4662.87",
            "4610.00",
            "4619.77",
            "16.743598",
            1504742399999,
            "77379.11058057",
            43,
            "8.0",
            "37000.0",
            "0",
        ],
    ]
    with pytest.raises(DataValidationError):
        parse_closed_klines(
            rows, **KW, timeframe=Timeframe.H4, now_ms=2_000_000_000_000, grace_ms=0
        )
    rejects: list[dict[str, Any]] = []
    out = parse_closed_klines(
        rows, **KW, timeframe=Timeframe.H4, now_ms=2_000_000_000_000, grace_ms=0, rejects=rejects
    )
    assert [c.open_time_ms for c in out] == [1504699200000, 1504728000000]
    assert rejects[0]["issue"] == "outage_placeholder"
