from __future__ import annotations

from cryptoquant.core.timeutils import Timeframe
from cryptoquant.data.flow import FlowAggregator
from cryptoquant.data.parsing import AggTrade

T0 = 1_796_083_200_000  # minute-aligned


def tr(i: int, ts: int, qty: float = 1.0, buyer_maker: bool = False) -> AggTrade:
    return AggTrade(i, 100.0, qty, 10 * i, 10 * i + 1, ts, buyer_maker)


def test_taker_sides_and_cvd() -> None:
    agg = FlowAggregator(Timeframe.M1, start_proven=True)
    agg.extend([tr(1, T0, 2.0, False), tr(2, T0 + 10, 0.5, True), tr(3, T0 + 60_000)])
    (bar,) = agg.drain()
    assert bar.taker_buy_base == 2.0 and bar.taker_sell_base == 0.5
    assert bar.delta_base == 1.5
    assert bar.trade_count == 4  # (l - f + 1) per agg trade
    assert bar.complete


def test_live_stream_first_bar_is_incomplete() -> None:
    agg = FlowAggregator(Timeframe.M1)  # joined mid-minute
    agg.extend([tr(1, T0 + 30_000), tr(2, T0 + 60_000), tr(3, T0 + 120_000)])
    first, second = agg.drain()
    assert not first.complete
    assert second.complete


def test_id_gap_marks_bars_incomplete() -> None:
    agg = FlowAggregator(Timeframe.M1, start_proven=True)
    agg.extend([tr(1, T0), tr(5, T0 + 10), tr(6, T0 + 60_000), tr(7, T0 + 120_000)])
    bars = agg.drain()
    assert agg.gaps_detected == 1
    assert not bars[0].complete
    assert bars[1].complete


def test_gap_at_bucket_boundary_marks_new_bar() -> None:
    agg = FlowAggregator(Timeframe.M1, start_proven=True)
    agg.extend([tr(1, T0), tr(9, T0 + 60_000), tr(10, T0 + 120_000)])
    b0, b1 = agg.drain()
    assert not b0.complete and not b1.complete


def test_duplicates_ignored_and_flush_incomplete() -> None:
    agg = FlowAggregator(Timeframe.M1, start_proven=True)
    agg.extend([tr(1, T0), tr(1, T0), tr(2, T0 + 5)])
    assert agg.out_of_order == 1
    (bar,) = agg.flush_all()
    assert bar.agg_count == 2
    assert not bar.complete  # end not proven
