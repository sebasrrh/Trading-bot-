"""Order book views, impact, costs, local book sync and monitor."""

from __future__ import annotations

import json
import sys
import threading

import pytest

from cryptoquant.config import AppConfig, CostConfig
from cryptoquant.core.errors import DataValidationError
from cryptoquant.data.parsing import AggTrade, BookLevel, BookTicker, OrderBookSnapshot
from cryptoquant.data.stream import DepthDiffEvent, build_stream_url, decode_message
from cryptoquant.microstructure.book import BookSource, BookView
from cryptoquant.microstructure.costs import (
    COMPONENTS,
    CostComponent,
    SideCost,
    modelled_round_trip,
    observed_round_trip,
    observed_side_cost,
    stressed,
)
from cryptoquant.microstructure.impact import volume_weighted_spread_bps, walk_book
from cryptoquant.microstructure.live import compare_books
from cryptoquant.microstructure.local_book import BookState, LocalOrderBook, SnapshotResult
from cryptoquant.microstructure.metrics import book_metrics
from cryptoquant.microstructure.monitor import BookMonitor


def view(
    bids: list[tuple[float, float]], asks: list[tuple[float, float]], ts: int = 1_000
) -> BookView:
    snap = OrderBookSnapshot(
        "BTC/USDT",
        ts,
        1,
        tuple(BookLevel(p, q) for p, q in bids),
        tuple(BookLevel(p, q) for p, q in asks),
    )
    return BookView.from_snapshot(snap)


SIMPLE = view([(100.0, 1.0), (99.99, 2.0)], [(100.01, 1.0), (100.02, 2.0)])


# ------------------------------------------------------------------ book view


def test_view_basics_and_coverage() -> None:
    v = SIMPLE
    assert v.mid == pytest.approx(100.005)
    assert v.spread_bps == pytest.approx(0.01 / 100.005 * 1e4)
    assert v.microprice == pytest.approx(100.005)  # equal top sizes
    assert v.bid_coverage_bps == pytest.approx((100.005 - 99.99) / 100.005 * 1e4)
    assert v.covers(1.0) == (True, True)
    assert v.covers(5.0) == (False, False)  # beyond: depth figures are lower bounds
    bid, ask = v.depth_within(100.0)
    assert bid == pytest.approx(100.0 + 199.98)
    assert ask == pytest.approx(100.01 + 200.04)
    t = v.truncated(1)
    assert t.bid_floor == 100.0 and len(t.asks) == 1


def test_view_rejects_bad_books() -> None:
    with pytest.raises(DataValidationError):
        view([(100.0, 1.0)], [(100.0, 1.0)])  # locked
    with pytest.raises(DataValidationError):
        BookView(
            "X",
            BookSource.LOCAL_BOOK,
            0,
            None,
            1,
            (BookLevel(99, 1),),
            (BookLevel(101, 1),),
            bid_floor=99.5,
            ask_ceiling=101,
        )


# ------------------------------------------------------------------ impact


def test_walk_book_splits_spread_and_impact() -> None:
    f = walk_book(SIMPLE, "buy", 150.0)
    assert f.complete and f.levels_used == 2
    base = 100.01 / 100.01 + 49.99 / 100.02
    assert f.avg_price == pytest.approx(150.0 / base)
    mid = 100.005
    assert f.half_spread_bps == pytest.approx(0.005 / mid * 1e4)
    assert f.impact_bps == pytest.approx((f.avg_price - 100.01) / mid * 1e4)
    # The total equals the distance from mid to the average fill: spread counted once.
    assert f.book_cost_bps == pytest.approx((f.avg_price - mid) / mid * 1e4)
    s = walk_book(SIMPLE, "sell", 50.0)
    assert s.levels_used == 1 and s.impact_bps == pytest.approx(0.0)


def test_walk_book_refuses_to_extrapolate() -> None:
    f = walk_book(SIMPLE, "buy", 1_000.0)  # visible asks hold ~300 quote
    assert not f.complete
    assert f.book_cost_bps is None and f.impact_bps is None
    assert volume_weighted_spread_bps(SIMPLE, 1_000.0) is None
    with pytest.raises(ValueError):
        walk_book(SIMPLE, "buy", 0.0)


def test_volume_weighted_spread_small_size_is_quoted_spread() -> None:
    assert volume_weighted_spread_bps(SIMPLE, 10.0) == pytest.approx(SIMPLE.spread_bps)


# ------------------------------------------------------------------ costs


def test_observed_and_modelled_costs_no_double_counting(cfg: AppConfig) -> None:
    entry = walk_book(SIMPLE, "buy", 150.0)
    exit_ = walk_book(SIMPLE, "sell", 150.0)
    rt = observed_round_trip(entry, exit_, cfg.costs)
    for side, fill in ((rt.entry, entry), (rt.exit, exit_)):
        assert sorted(c.name for c in side.components) == sorted(COMPONENTS)
        assert side.total_bps == pytest.approx(
            cfg.costs.taker_fee_bps + fill.book_cost_bps + cfg.costs.latency_slippage_bps
        )
        assert side.fully_observed_market_cost
        assert side.component("fee").basis == "assumed"
    model = modelled_round_trip(cfg.costs)
    assert [c.name for c in model.entry.components] == [c.name for c in rt.entry.components]
    assert not model.entry.fully_observed_market_cost
    assert model.total_bps == pytest.approx(
        2
        * (
            cfg.costs.taker_fee_bps
            + cfg.costs.modelled_half_spread_bps
            + cfg.costs.modelled_impact_bps
            + cfg.costs.latency_slippage_bps
        )
    )
    assert "estimate" in rt.notes[0]
    json.dumps(rt.as_dict())


def test_cost_components_are_guarded(cfg: AppConfig) -> None:
    with pytest.raises(ValueError):
        CostComponent("spread", 1.0, "observed")  # unknown name: no 'full spread' line
    with pytest.raises(ValueError):
        CostComponent("fee", -1.0, "assumed")
    fee = CostComponent("fee", 10.0, "assumed")
    with pytest.raises(ValueError):  # duplicate fee = double counting
        SideCost(
            "buy",
            (
                fee,
                fee,
                CostComponent("impact", 0, "observed"),
                CostComponent("latency", 1, "assumed"),
            ),
        )
    with pytest.raises(ValueError):
        observed_side_cost(walk_book(SIMPLE, "buy", 10_000.0), cfg.costs)


def test_stress_multipliers(cfg: AppConfig) -> None:
    base = modelled_round_trip(cfg.costs).entry
    s = stressed(base, 2.0, 4.0)
    assert s.component("fee").bps == 2 * base.component("fee").bps
    assert s.component("half_spread").bps == 4 * base.component("half_spread").bps
    assert s.component("latency").bps == 4 * base.component("latency").bps


def test_cost_config_validation() -> None:
    with pytest.raises(ValueError):
        CostConfig(taker_fee_bps=10, maker_fee_bps=10, latency_slippage_bps=-1, latency_ms=1)


# ------------------------------------------------------------------ metrics


def test_book_metrics_flags_incomplete_bands() -> None:
    m = book_metrics(
        SIMPLE,
        bands_bps=(1.0, 10.0),
        levels=(1, 5),
        concentration_band_bps=10.0,
        vw_spread_notionals=(10.0, 1e6),
    )
    assert m["basis"] == "observed"
    assert m["depth_bands"]["1"]["complete"] == [True, True]
    assert m["depth_bands"]["10"]["complete"] == [False, False]
    assert m["depth_levels"]["1"]["imbalance"] == pytest.approx((100.0 - 100.01) / 200.01)
    conc = m["concentration"]["bid"]
    assert conc["levels"] == 2 and 0.5 < conc["hhi"] <= 1.0
    assert m["volume_weighted_spread_bps"]["1e+06"] is None
    json.dumps(m)


# ------------------------------------------------------------------ local book


def diff(first: int, final: int, bids=(), asks=(), ts: int = 2_000) -> DepthDiffEvent:  # type: ignore[no-untyped-def]
    return DepthDiffEvent(first, final, ts, ts, tuple(bids), tuple(asks))


def snapshot(last_id: int) -> OrderBookSnapshot:
    return OrderBookSnapshot(
        "BTC/USDT",
        1_500,
        last_id,
        (BookLevel(100.0, 1.0), BookLevel(99.0, 1.0), BookLevel(98.0, 1.0)),
        (BookLevel(101.0, 1.0), BookLevel(102.0, 1.0), BookLevel(103.0, 1.0)),
    )


def test_local_book_official_sync_procedure() -> None:
    book = LocalOrderBook("BTC/USDT")
    assert book.apply_snapshot(snapshot(10)) is SnapshotResult.NO_EVENTS_YET
    book.on_event(diff(8, 12, bids=[(100.0, 5.0)]))
    book.on_event(diff(13, 14, asks=[(101.0, 0.0)]))  # remove best ask
    assert book.state is BookState.SYNCING and book.needs_snapshot
    assert book.apply_snapshot(snapshot(7)) is SnapshotResult.SNAPSHOT_TOO_OLD  # 7 < U=8
    assert book.apply_snapshot(snapshot(10)) is SnapshotResult.APPLIED
    assert book.state is BookState.LIVE and book.update_id == 14
    v = book.view()
    assert v is not None and v.source is BookSource.LOCAL_BOOK
    assert v.bids[0] == BookLevel(100.0, 5.0)
    assert v.best_ask == 102.0
    # Old event ignored, next contiguous one applied.
    book.on_event(diff(5, 9, bids=[(100.0, 99.0)]))
    assert book.events_ignored == 1 and book.view().bids[0].qty == 5.0  # type: ignore[union-attr]
    book.on_event(diff(15, 15, bids=[(99.5, 2.0)]))
    assert book.view().bids[1] == BookLevel(99.5, 2.0)  # type: ignore[union-attr]


def test_local_book_gap_discards_book() -> None:
    book = LocalOrderBook("BTC/USDT")
    book.on_event(diff(11, 12))
    # Official rule: snapshot id strictly below the first buffered U -> fetch again.
    assert book.apply_snapshot(snapshot(10)) is SnapshotResult.SNAPSHOT_TOO_OLD
    book.on_event(diff(13, 13))
    assert book.apply_snapshot(snapshot(12)) is SnapshotResult.APPLIED
    book.on_event(diff(15, 16))  # 14 missing
    assert book.state is BookState.DESYNCED and book.gaps_detected == 1
    assert book.view() is None and book.needs_snapshot


def test_local_book_gap_between_snapshot_and_buffer() -> None:
    book = LocalOrderBook("BTC/USDT")
    book.on_event(diff(20, 25))
    assert book.apply_snapshot(snapshot(30)) is SnapshotResult.APPLIED  # all buffered old
    book2 = LocalOrderBook("BTC/USDT")
    book2.on_event(diff(5, 6))
    book2.on_event(diff(15, 16))  # buffer itself has a hole after the snapshot id
    assert book2.apply_snapshot(snapshot(10)) is SnapshotResult.GAP_AFTER_SNAPSHOT
    assert book2.state is BookState.SYNCING


def test_local_book_crossed_update_is_corruption() -> None:
    book = LocalOrderBook("BTC/USDT")
    book.on_event(diff(10, 11))
    book.apply_snapshot(snapshot(10))
    book.on_event(diff(12, 12, bids=[(101.5, 1.0)]))  # bid above best ask
    assert book.state is BookState.DESYNCED and book.corruptions_detected == 1


def test_local_book_trusted_range_excludes_unknown_levels() -> None:
    book = LocalOrderBook("BTC/USDT")
    book.on_event(diff(10, 11))
    book.apply_snapshot(snapshot(10))
    # Levels outside the snapshot range become known only if they change: never trusted.
    book.on_event(diff(12, 12, bids=[(90.0, 50.0)], asks=[(110.0, 50.0)]))
    v = book.view()
    assert v is not None
    assert min(lv.price for lv in v.bids) == 98.0
    assert max(lv.price for lv in v.asks) == 103.0
    assert v.bid_floor == 98.0


def test_local_book_disconnect_and_buffer_cap() -> None:
    book = LocalOrderBook("BTC/USDT", max_buffer=3)
    book.on_event(diff(10, 11))
    book.apply_snapshot(snapshot(10))
    book.mark_disconnected()
    assert book.state is BookState.DESYNCED and book.view() is None
    for i in range(5):
        book.on_event(diff(20 + i, 20 + i))
    assert book.buffer_overflows == 2


# ------------------------------------------------------------------ stream


def test_diff_depth_stream_decoding() -> None:
    url = build_stream_url("wss://x", "BTCUSDT", (), 20, diff_depth=True)
    assert url.endswith("btcusdt@aggTrade/btcusdt@bookTicker/btcusdt@depth@100ms")
    raw = json.dumps(
        {
            "stream": "btcusdt@depth@100ms",
            "data": {
                "e": "depthUpdate",
                "E": 123,
                "s": "BTCUSDT",
                "U": 157,
                "u": 160,
                "b": [["0.0024", "10"]],
                "a": [["0.0026", "0"]],
            },
        }
    )
    ev = decode_message(raw, exchange="binance", symbol="BTC/USDT", local_ts_ms=999)
    assert isinstance(ev, DepthDiffEvent)
    assert (ev.first_update_id, ev.final_update_id, ev.event_ms) == (157, 160, 123)
    assert ev.asks == ((0.0026, 0.0),)
    bad = raw.replace('"U": 157', '"U": 161')
    with pytest.raises(DataValidationError):
        decode_message(bad, exchange="binance", symbol="BTC/USDT", local_ts_ms=999)


# ------------------------------------------------------------------ monitor


def test_monitor_ofi_flow_and_baselines() -> None:
    m = BookMonitor(band_bps=100.0, baseline_window_s=10, volatility_window_s=5, flow_window_s=10)
    t0 = BookTicker("BTC/USDT", 1_000, 1, 100.0, 2.0, 101.0, 3.0)
    t1 = BookTicker("BTC/USDT", 1_100, 2, 100.0, 5.0, 101.0, 3.0)  # bid size +3
    t2 = BookTicker("BTC/USDT", 1_200, 3, 100.0, 5.0, 100.5, 1.0)  # ask improves
    for t in (t0, t1, t2):
        m.add_ticker(t)
    # e1 = 5 - 2 = 3; e2 = (5 - 5) - 1 = -1
    assert m.stats(1_200).ofi_base == pytest.approx(2.0)
    m.add_trade(AggTrade(1, 100, 2.0, 1, 1, 1_000, False), 1_000)  # taker buy
    m.add_trade(AggTrade(2, 100, 0.5, 2, 2, 1_000, True), 1_000)  # taker sell
    st = m.stats(1_500)
    assert (st.taker_buy_base, st.taker_sell_base, st.cvd_base) == (2.0, 0.5, 1.5)
    m.add_book(view([(99.0, 1.0)], [(101.0, 1.0)], ts=2_000))
    m.add_book(view([(100.0, 1.0)], [(102.0, 1.0)], ts=3_000))
    st = m.stats(3_000)
    assert st.samples == 2 and st.median_spread_bps is not None
    assert st.mid_range_bps == pytest.approx(1.0 / 100.5 * 1e4)
    assert m.stats(20_000).samples == 0  # baseline window expired


def test_compare_books_only_inside_both_trusted_ranges() -> None:
    a = view([(100.0, 1.0), (99.0, 1.0), (98.0, 1.0)], [(101.0, 1.0), (102.0, 1.0)])
    same = view([(100.0, 1.0), (99.0, 1.0)], [(101.0, 1.0), (102.0, 1.0), (103.0, 9.0)])
    r = compare_books(a, same, 0)
    assert r.ok and r.compared_levels == 4  # 98 and 103 are outside one of the ranges
    diff_qty = view([(100.0, 1.0), (99.0, 2.0)], [(101.0, 1.0), (102.0, 1.0)])
    r2 = compare_books(a, diff_qty, 0)
    assert not r2.ok and r2.mismatched_levels == 1
    assert r2.examples[0] == {"side": "bid", "price": 99.0, "primary": 1.0, "fresh": 2.0}


def test_local_book_is_safe_across_threads() -> None:
    """Regression: a live run crashed when a worker thread read the book mid-update."""
    book = LocalOrderBook("BTC/USDT")
    book.on_event(diff(10, 11))
    # Realistic size: ~2,000 levels make the read window long enough to collide.
    big = OrderBookSnapshot(
        "BTC/USDT",
        1_500,
        10,
        tuple(BookLevel(round(100.0 - i * 0.01, 2), 1.0) for i in range(1_000)),
        tuple(BookLevel(round(101.0 + i * 0.01, 2), 1.0) for i in range(1_000)),
    )
    book.apply_snapshot(big)
    errors: list[BaseException] = []
    stop = threading.Event()

    def reader() -> None:
        try:
            while not stop.is_set():
                book.view()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(3)]
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # switch threads constantly to expose races
    try:
        for t in threads:
            t.start()
        uid = 12
        for i in range(300):
            p = round(99.9 - (i % 50) * 0.01, 2)  # inside the trusted range
            book.on_event(diff(uid, uid, bids=[(p, 0.0 if i % 2 else 1.0)]))
            uid += 1
    finally:
        stop.set()
        for t in threads:
            t.join()
        sys.setswitchinterval(old)
    assert errors == []
    assert book.state is BookState.LIVE
