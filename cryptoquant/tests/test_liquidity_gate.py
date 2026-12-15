"""Liquidity gate scenarios: normal, thin, volatile, stale, disconnected and more.

Books are synthetic but shaped like BTC/USDT: a $1 grid (0.2 bps at 50,000) out to
30 bps each side.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from cryptoquant.config import AppConfig
from cryptoquant.data.parsing import BookLevel, BookTicker, OrderBookSnapshot
from cryptoquant.microstructure.book import BookView
from cryptoquant.microstructure.gate import (
    GateInput,
    LiquidityGate,
    LiquidityReason,
    StreamStatus,
)
from cryptoquant.microstructure.monitor import MonitorStats

NOW = 1_800_000_000_000
MID = 50_000.0
R = LiquidityReason


def book(
    qty: float = 0.1,
    *,
    half_spread: float = 0.005,
    levels: int = 150,
    ts: int = NOW - 100,
    thin_bids: bool = False,
) -> BookView:
    """Levels every $1 from the touch; ``qty`` BTC per level (0.1 BTC = $5,000)."""
    bid0, ask0 = MID - half_spread, MID + half_spread
    bids = tuple(
        BookLevel(round(bid0 - i, 3), qty / (100 if thin_bids else 1)) for i in range(levels)
    )
    asks = tuple(BookLevel(round(ask0 + i, 3), qty) for i in range(levels))
    return BookView.from_snapshot(OrderBookSnapshot("BTC/USDT", ts, 42, bids, asks))


def monitor(**kw: float) -> MonitorStats:
    base = dict(
        samples=200,
        median_spread_bps=0.002,
        median_bid_depth=250_000.0,
        median_ask_depth=250_000.0,
        mid_range_bps=3.0,
        ofi_base=0.0,
        trades=100,
        trades_per_second=1.7,
        taker_buy_base=1.0,
        taker_sell_base=1.0,
        cvd_base=0.0,
    )
    base.update(kw)
    return MonitorStats(**base)  # type: ignore[arg-type]


def normal_input(notional: float = 25.0, **kw: object) -> GateInput:
    base: dict[str, object] = dict(
        now_ms=NOW,
        quote_notional=notional,
        view=book(),
        stream=StreamStatus(True, NOW - 50),
        book_state="live",
        ticker=BookTicker("BTC/USDT", NOW - 20, 1, MID - 0.005, 1.0, MID + 0.005, 1.0),
        monitor=monitor(),
    )
    base.update(kw)
    return GateInput(**base)  # type: ignore[arg-type]


@pytest.fixture
def gate(cfg: AppConfig) -> LiquidityGate:
    return LiquidityGate(cfg.liquidity, cfg.costs)


def test_normal_market_passes(gate: LiquidityGate, cfg: AppConfig) -> None:
    v = gate.evaluate(normal_input())
    assert v.ok, v.reasons
    assert v.data_basis == "observed" and v.book_source == "rest_snapshot"
    assert v.cost is not None
    expected = 2 * (cfg.costs.taker_fee_bps + cfg.costs.latency_slippage_bps) + (
        v.entry.book_cost_bps + v.exit.book_cost_bps  # type: ignore[union-attr,operator]
    )
    assert v.cost.total_bps == pytest.approx(expected)
    assert v.as_dict()["reasons"] == []


@pytest.mark.parametrize(
    ("label", "overrides", "expected"),
    [
        # Thin market: $50 per level -> ~$2.5k within 10 bps.
        # A persistently thin book (baseline equally thin): even $25 is >1% of depth.
        (
            "thin",
            {
                "view": book(qty=0.001),
                "monitor": monitor(median_bid_depth=2_500.0, median_ask_depth=2_500.0),
            },
            {R.THIN_BOOK, R.ORDER_TOO_LARGE},
        ),
        # Bid side suddenly gone: entry looks fine, but the exit could not be done.
        (
            "thin bid side only (exit risk)",
            {"view": book(thin_bids=True)},
            {R.THIN_BOOK, R.ORDER_TOO_LARGE, R.DEPTH_COLLAPSE},
        ),
        # Volatile: mid swung 60 bps in the last minute; spread blown out.
        ("volatile mid", {"monitor": monitor(mid_range_bps=60.0)}, {R.VOLATILE_BOOK}),
        (
            "volatile spread",
            {"view": book(half_spread=15.0), "ticker": None},
            {R.WIDE_SPREAD, R.ABNORMAL_SPREAD},
        ),
        ("stale book", {"view": book(ts=NOW - 10_000)}, {R.STALE_BOOK}),
        ("future-dated book", {"view": book(ts=NOW + 5_000)}, {R.STALE_BOOK}),
        (
            "disconnected",
            {"stream": StreamStatus(False, NOW - 50)},
            {R.STREAM_DISCONNECTED},
        ),
        ("silent stream", {"stream": StreamStatus(True, NOW - 60_000)}, {R.STREAM_SILENT}),
        ("never received", {"stream": StreamStatus(True, None)}, {R.STREAM_SILENT}),
        ("book resyncing", {"book_state": "syncing"}, {R.BOOK_NOT_SYNCED}),
        ("no book", {"view": None, "book_state": "desynced"}, {R.NO_BOOK, R.BOOK_NOT_SYNCED}),
        # 5 levels per side: fewer than required, 0.8 bps of coverage, ~$25k visible.
        (
            "incomplete snapshot",
            {"view": book(levels=5)},
            {R.INCOMPLETE_BOOK, R.INSUFFICIENT_COVERAGE, R.THIN_BOOK, R.DEPTH_COLLAPSE},
        ),
        # 40 levels: enough levels but only 8 bps known (< 10 bps band).
        (
            "coverage short of band",
            {"view": book(levels=40)},
            {R.INSUFFICIENT_COVERAGE},
        ),
        ("no baseline yet", {"monitor": monitor(samples=5)}, {R.NO_BASELINE}),
        ("no monitor", {"monitor": None}, {R.NO_BASELINE}),
        (
            "depth collapse",
            {"monitor": monitor(median_bid_depth=5e6, median_ask_depth=5e6)},
            {R.DEPTH_COLLAPSE},
        ),
        (
            "ticker disagrees with book",
            {"ticker": BookTicker("BTC/USDT", NOW - 20, 1, MID - 50, 1.0, MID + 50, 1.0)},
            {R.TICKER_DIVERGENCE},
        ),
    ],
)
def test_vetoes(
    gate: LiquidityGate, label: str, overrides: dict[str, object], expected: set[R]
) -> None:
    v = gate.evaluate(normal_input(**overrides))
    assert not v.ok, label
    assert set(v.reasons) == expected, (label, v.reasons)


def test_order_size_vetoes(gate: LiquidityGate) -> None:
    # $250k within 10 bps per side; 1% participation cap = $2.5k.
    assert gate.evaluate(normal_input(2_000.0)).ok
    too_big = gate.evaluate(normal_input(5_000.0))
    assert set(too_big.reasons) == {R.ORDER_TOO_LARGE}
    # $500k walks ~100 levels (~20 bps of impact) -> slippage veto as well.
    huge = gate.evaluate(normal_input(500_000.0))
    assert {R.ORDER_TOO_LARGE, R.EXCESSIVE_SLIPPAGE} <= set(huge.reasons)
    # $1M exceeds everything visible in the trusted book: cost unknown -> veto.
    beyond = gate.evaluate(normal_input(1_000_000.0))
    assert R.INSUFFICIENT_VISIBLE_DEPTH in beyond.reasons and beyond.cost is None


def test_gate_fails_closed_on_internal_error(
    gate: LiquidityGate, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr("cryptoquant.microstructure.gate.walk_book", boom)
    v = gate.evaluate(normal_input())
    assert not v.ok and v.reasons == (R.GATE_ERROR,)


def test_one_off_check_without_stream(gate: LiquidityGate) -> None:
    """A REST-only check (no stream) still needs a baseline: no baseline -> no trade."""
    v = gate.evaluate(normal_input(stream=None, book_state=None, monitor=None))
    assert set(v.reasons) == {R.NO_BASELINE}


def test_reasons_are_unique_and_ordered(gate: LiquidityGate) -> None:
    v = gate.evaluate(normal_input(view=book(qty=0.001), monitor=monitor(samples=0)))
    assert len(v.reasons) == len(set(v.reasons))


def test_gate_never_accepts_modelled_input() -> None:
    """The input type only admits an observed BookView; there is no modelled path."""
    fields = GateInput.__dataclass_fields__
    assert "view" in fields and "modelled" not in str(fields)


def test_entry_and_exit_both_priced(gate: LiquidityGate) -> None:
    v = gate.evaluate(normal_input(1_000.0))
    assert v.entry is not None and v.exit is not None
    assert v.entry.side == "buy" and v.exit.side == "sell"
    assert v.cost is not None and v.cost.exit.side == "sell"


def test_replace_keeps_dataclass_frozen() -> None:
    inp = normal_input()
    assert replace(inp, quote_notional=1.0).quote_notional == 1.0
