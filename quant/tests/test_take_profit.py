"""Take-profit level (+$150): the 'pause' rule (no bets for 12 h) and the
Kalshi paper rule 'secure' (from then on only bets that pass secure.check)."""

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
    cfg = kalshi_paper_config(after_target="pause")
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


# ---- secure-only mode ---------------------------------------------------

import math  # noqa: E402

import pytest  # noqa: E402

from btc15m.secure import SecureConfig, check  # noqa: E402


def _snap(S=100_800.0, K=100_000.0, tau=120.0, rv=1e-8):
    # 80 bps above the strike, 2 min left, 1 bp/s^0.5 volatility (doubled: z = 4.4)
    return {"S": S, "K": K, "tau_s": tau, "tau_eff_s": tau - 40.0, "k_official": 1.0, "logm": math.log(S / K),
            "rv_300": rv, "rv_900": rv, "rv_3600": rv}


def _chk(**kw):
    a = dict(snap=_snap(), pv={"sigma_rate": 1e-8}, p_model=0.995, p_formula=0.993, bid=0.93, ask=0.94,
             safe_reasons=[], basis_mu_bps=0.0, basis_sd_bps=2.0, comp=100_790.0, comp_n=3)
    a.update(kw)
    return check(SecureConfig(), **a)


def test_secure_check_passes_only_when_everything_agrees():
    ok = _chk()
    assert ok.ok and ok.side == "buy_yes" and ok.z >= 4 and ok.margin_bps >= 8 and 0.99 < ok.q <= 0.993
    no = _chk(snap=_snap(S=99_200.0), comp=99_210.0, p_model=0.005, p_formula=0.01, bid=0.06, ask=0.07)
    assert no.ok and no.side == "buy_no"
    cases = {
        "too_early": dict(snap=_snap(tau=600.0)),
        "too_close_to_strike": dict(snap=_snap(rv=4e-7), pv={"sigma_rate": 4e-7}),
        "too_few_venues": dict(comp_n=1),
        "prices_disagree": dict(comp=99_990.0),
        "models_disagree": dict(p_formula=0.9),
        "market_disagrees": dict(bid=0.55, ask=0.6),
        "not_clean:stale_spot": dict(safe_reasons=["stale_spot"]),
        "no_official_strike": dict(snap=dict(_snap(), k_official=0.0)),
    }
    for reason, kw in cases.items():
        r = _chk(**kw)
        assert not r.ok and reason in r.failed, (reason, r)
    # a large index correction can move the price back towards the strike
    assert not _chk(basis_mu_bps=25.0).ok and _chk(basis_mu_bps=-25.0).ok


def _reach_target(eng, ts):
    wid = 1
    while not eng.secure_only:
        assert eng.paused_until == 0
        _win(eng, wid, ts)
        wid, ts = wid + 1, ts + 900 * NS_PER_S
    return wid, ts


def test_after_150_only_secure_bets_and_a_secure_loss_pauses():
    cfg = kalshi_paper_config()
    assert cfg.after_target == "secure" and cfg.secure_max_frac == 0.02
    eng = DecisionEngine(cfg)
    wid, ts = _reach_target(eng, 1000 * H)
    assert eng.bankroll - 1000.0 >= 150.0 and eng.paused_until == 0 and eng.secure_since > 0
    # a big model edge is no longer enough
    d = eng.decide(0.9, 0.39, 0.40, 120.0, wid, ts, bid_size=1e6, ask_size=1e6)
    assert d.action == "abstain" and d.reason == "not_secure:no_check"
    bad = _chk(comp_n=0)
    assert eng.decide(0.9, 0.93, 0.94, 120.0, wid, ts, bid_size=1e6, ask_size=1e6, secure=bad).reason == "not_secure:too_few_venues"
    # secure: bets the secure side with at most 2 % of the bankroll
    good = _chk()
    d = eng.decide(0.2, 0.93, 0.94, 120.0, wid, ts, bid_size=1e6, ask_size=1e6, secure=good)  # model p ignored
    assert d.action == "buy_yes" and d.reason == "secure" and d.frac <= 0.02 + 1e-9 and d.edge >= 0.01
    # no bet when the price leaves no edge after fees
    assert eng.decide(0.99, 0.985, 0.99, 120.0, wid, ts, bid_size=1e6, ask_size=1e6, secure=good).reason == "edge_below_threshold"
    eng.fill(d, wid, ts, good.q)
    before = eng.bankroll
    eng.settle(wid, 0, ts + 120 * NS_PER_S)  # the 'secure' bet lost
    assert eng.bankroll < before and eng.paused_until == ts + 120 * NS_PER_S + 12 * H
    assert eng.secure_only  # still secure-only after the pause
    e2 = DecisionEngine(cfg)
    e2.load_state(eng.to_state())
    assert e2.secure_only and e2.paused_until == eng.paused_until


def test_old_paused_account_continues_in_secure_mode():
    old = DecisionEngine(kalshi_paper_config(after_target="pause"))
    _, ts = 0, 1000 * H
    while old.paused_until == 0:
        _win(old, len(old.fills) + 1, ts)
        ts += 900 * NS_PER_S
    st = old.to_state()
    st.pop("secure_only"), st.pop("secure_since")  # a file saved before this rule existed
    new = DecisionEngine(kalshi_paper_config())
    new.load_state(st)
    assert new.secure_only and new.paused_until == 0 and new.bankroll == old.bankroll


def test_upgrade_rules_keeps_balances(tmp_path):
    from btc15m.live_feed import SimClock
    from btc15m.live_scorer import LiveConfig, LiveEngine
    from btc15m.recorder import Recorder
    from btc15m.state_engine import preset_config
    from test_kalshi import _FakeKalshi
    from test_parity import _StubModel

    out = str(tmp_path)
    cfg = preset_config("kalshi_spot")
    clock = SimClock(10**18, 1.0)
    mk = lambda dc, up=False: LiveEngine(_StubModel(cfg), LiveConfig(out_dir=out, persist_paper=True, dashboard=False,  # noqa: E731
                                                                       settlement_basis=False, upgrade_rules=up),
                                          clock, _FakeKalshi(clock, -1), dc, Recorder(out), engine_cfg=cfg)
    e1 = mk(kalshi_paper_config(after_target="pause"))
    e1.decision.bankroll, e1.decision.paused_until = 1160.0, 10**18 + 3600 * NS_PER_S
    e1.save_paper()
    with pytest.raises(SystemExit):
        mk(kalshi_paper_config()).load_paper()
    e2 = mk(kalshi_paper_config(), up=True)
    msg = e2.load_paper()
    assert "rules upgraded" in msg and e2.decision.bankroll == 1160.0 and e2.decision.secure_only
    assert "rules_change" in open(f"{out}/paper_fills.jsonl").read()
    assert "restored" in mk(kalshi_paper_config()).load_paper()  # the upgraded file now matches the new rules


def test_secure_only_mode_runs_in_the_live_engine(tmp_path):
    import asyncio

    from btc15m.core import SPOT
    from btc15m.data_pipeline import SyntheticConfig, generate_synthetic
    from btc15m.live_feed import FEEDS, SimClock, SimulatedExchange
    from btc15m.live_scorer import LiveConfig, LiveEngine, adapt_engine_config
    from btc15m.recorder import Recorder, load_scored
    from btc15m.state_engine import preset_config
    from test_kalshi import _FakeKalshi
    from test_parity import _StubModel

    cfg, _ = adapt_engine_config(preset_config("kalshi_spot").to_dict(), FEEDS["coinbase"])
    tape = generate_synthetic(SyntheticConfig(days=0.03, seed=5))
    out = str(tmp_path / "live")

    async def run():
        clock = SimClock(int(tape.regime_ts[0]), speed=400.0)
        lc = LiveConfig(cadence_s=1.0, dashboard=False, out_dir=out, persist_paper=True, composite=False)
        eng = LiveEngine(_StubModel(cfg), lc, clock, _FakeKalshi(clock, flip_wid=-1), kalshi_paper_config(), Recorder(out),
                         engine_cfg=cfg, source={"kind": "live", "feed": "coinbase", "label": "COINBASE", "symbol": "BTC-USD"})
        eng.model_path = ""
        eng.decision.secure_only = eng.shadow.secure_only = True
        sim = SimulatedExchange(tape, clock, fmt="coinbase")
        eng.feed_stats = {SPOT: sim.stats[SPOT]}

        async def stopper():
            while not sim.done:
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.4)
            eng.stop.set()

        asyncio.get_running_loop().create_task(stopper())
        await eng.run([sim], sim, duration_s=60)
        return eng

    eng = asyncio.run(run())
    rows = load_scored(out)
    assert len(rows) and rows["secure_reason"].notna().all()
    # without other exchanges live nothing is secure, so every decision abstains
    assert set(rows["reason"]) <= {r for r in rows["reason"] if r.startswith("not_secure:") or r in ("safe_mode", "tau_gate", "no_quote")}
    assert (rows["action"] == "abstain").all()
    st = eng.public_state()
    assert st["paper"]["secure_only"]["model"] and st["paper"]["secure_last"]["failed"]
