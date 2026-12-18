"""Take-profit pause: no new bets for 12 h once a paper account is +$150."""

from btc15m.core import NS_PER_S
from btc15m.validation_ev import DecisionEngine, kalshi_paper_config

H = 3600 * NS_PER_S


def _win(eng, wid, ts):
    """One YES bet at 40c that wins (p = 0.9 is a large edge)."""
    d = eng.decide(0.9, 0.39, 0.40, 300.0, wid, ts, bid_size=1e6, ask_size=1e6)
    assert d.action == "buy_yes", d
    eng.fill(d, wid, ts, 0.9)
    return eng.settle(wid, 1, ts + 300 * NS_PER_S)


def test_take_profit_pause_and_new_reference():
    cfg = kalshi_paper_config()
    assert cfg.take_profit_usd == 150.0 and cfg.take_profit_pause_s == 12 * 3600 and cfg.daily_dd_cap == 1.0
    eng = DecisionEngine(cfg)
    ts, wid = 1000 * H, 1
    while eng.bankroll - 1000.0 < 150.0:
        assert eng.paused_until == 0
        _win(eng, wid, ts)
        wid, ts = wid + 1, ts + 900 * NS_PER_S
    hit = eng.bankroll
    t_pause = eng.paused_until
    assert eng.tp_ref == hit and t_pause > ts
    # paused: no bet, whatever the edge, until 12 h after the settlement
    assert eng.decide(0.9, 0.39, 0.40, 300.0, wid, ts, bid_size=1e6, ask_size=1e6).reason == "take_profit_pause"
    assert eng.decide(0.9, 0.39, 0.40, 300.0, wid, t_pause - 1, bid_size=1e6, ask_size=1e6).reason == "take_profit_pause"
    assert eng.decide(0.9, 0.39, 0.40, 300.0, wid, t_pause, bid_size=1e6, ask_size=1e6).action == "buy_yes"
    # the next pause needs another $150 above the level of the first one
    _win(eng, wid, t_pause)
    assert eng.paused_until == t_pause or eng.bankroll - hit >= 150.0
    # survives a restart
    e2 = DecisionEngine(cfg)
    e2.load_state(eng.to_state())
    assert (e2.tp_ref, e2.paused_until) == (eng.tp_ref, eng.paused_until)
    # older state files (no pause fields) load with the defaults
    st = eng.to_state()
    st.pop("tp_ref"), st.pop("paused_until")
    e3 = DecisionEngine(cfg)
    e3.load_state(st)
    assert e3.tp_ref == 1000.0 and e3.paused_until == 0


def test_losses_do_not_pause():
    eng = DecisionEngine(kalshi_paper_config())
    ts = 1000 * H
    for wid in range(1, 30):
        d = eng.decide(0.9, 0.39, 0.40, 300.0, wid, ts, bid_size=1e6, ask_size=1e6)
        if d.action == "abstain":
            break
        eng.fill(d, wid, ts, 0.9)
        eng.settle(wid, 0, ts + 300 * NS_PER_S)
        ts += 900 * NS_PER_S
    assert eng.paused_until == 0 and eng.bankroll < 1000.0 and not eng.halted  # no daily stop either
