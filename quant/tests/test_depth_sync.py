from btc15m.core import BookDelta
from btc15m.state_engine import DepthSynchronizer, L2Book


def d(U, u, pu=-1, b=((100.0, 1.0),)):
    return BookDelta(0, 0, "spot", b, (), U, u, pu)


def test_spot_sync_and_gap():
    s = DepthSynchronizer("spot")
    for x in (d(1, 5), d(6, 9), d(10, 12)):
        assert s.on_delta(x) == ([], False)
    todo, ok = s.on_snapshot(7)  # drop u<=7; first must straddle 8
    assert ok and [x.final_id for x in todo] == [9, 12]
    assert s.on_delta(d(13, 15))[0][0].final_id == 15
    todo, gap = s.on_delta(d(17, 18))  # 16 missing
    assert gap and s.needs_snapshot and not s.live


def test_futures_pu_chain():
    s = DepthSynchronizer("futures")
    s.on_delta(d(5, 10, 4))
    s.on_delta(d(11, 14, 10))
    todo, ok = s.on_snapshot(8)
    assert ok and [x.final_id for x in todo] == [10, 14]
    assert s.on_delta(d(15, 20, 14))[0]
    assert s.on_delta(d(22, 25, 21))[1]  # pu != last u


def test_snapshot_too_old_refetches():
    s = DepthSynchronizer("spot")
    s.on_delta(d(50, 60))
    todo, ok = s.on_snapshot(10)
    assert not ok and s.needs_snapshot


def test_book_best_tracking():
    b = L2Book()
    b.load([(100.0, 1.0), (99.0, 2.0)], [(101.0, 1.0), (102.0, 1.0)])
    b.apply([(100.0, 0.0)], [(100.5, 3.0)])
    assert b.best_bid == 99.0 and b.best_ask == 100.5 and b.valid
