"""Inverse experiment (--inverse): mirror accounts take the opposite side of
every bet; without the flag nothing changes."""

import asyncio
import json

import pytest

from btc15m.core import SPOT
from btc15m.data_pipeline import SyntheticConfig, generate_synthetic
from btc15m.live_feed import FEEDS, SimClock, SimulatedExchange
from btc15m.live_scorer import LiveConfig, LiveEngine, adapt_engine_config
from btc15m.recorder import Recorder
from btc15m.state_engine import preset_config
from btc15m.validation_ev import Decision, DecisionEngine, kalshi_paper_config, mirror_decision
from test_kalshi import _BullModel, _FakeKalshi


def test_mirror_takes_the_other_side_with_the_same_stake_share():
    cfg = kalshi_paper_config()
    orig, inv = DecisionEngine(cfg), DecisionEngine(cfg)
    d = orig.decide(0.9, 0.39, 0.40, 300.0, 1, 10**18, bid_size=1e6, ask_size=1e6)
    assert d.action == "buy_yes"
    m = mirror_decision(inv, d, 0.9, 0.39, 0.40, 1, bid_size=1e6, ask_size=1e6)
    assert m.action == "buy_no" and m.reason == "mirror"
    assert 0.615 < m.cost < 0.64  # NO at 1 - 0.39 plus slippage and fee
    assert m.frac == pytest.approx(d.frac, abs=m.cost / inv.bankroll)  # whole contracts
    assert m.edge < 0  # by the strategy's own view the opposite bet loses
    # the opposite of a NO is a YES; no bet stays no bet; depth caps the size
    d2 = Decision("buy_no", "edge", 0.1, 0.5, 0.05, 100, 10)
    m2 = mirror_decision(inv, d2, 0.3, 0.45, 0.47, 2, bid_size=1e6, ask_size=3)
    assert m2.action == "buy_yes" and m2.contracts == 3
    assert mirror_decision(inv, Decision("abstain", "tau_gate"), 0.5, 0.4, 0.6, 3).reason == "mirror:tau_gate"


def _run(out, inverse, tape, cfg):
    async def run():
        clock = SimClock(int(tape.regime_ts[0]), speed=400.0)
        lc = LiveConfig(cadence_s=1.0, dashboard=False, out_dir=out, persist_paper=True, settlement_basis=False,
                        inverse=inverse)
        fk = _FakeKalshi(clock, flip_wid=-1)
        eng = LiveEngine(_BullModel(cfg), lc, clock, fk, kalshi_paper_config(), Recorder(out), engine_cfg=cfg,
                         source={"kind": "live", "feed": "coinbase", "label": "COINBASE", "symbol": "BTC-USD"})
        eng.model_path = ""
        orig = eng._on_settlement

        def spy(s):
            fk.proxy[int(s["window_id"])] = int(s["y"])
            orig(s)

        eng._on_settlement = spy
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

    return asyncio.run(run())


def test_inverse_accounts_live_and_reversible(tmp_path):
    cfg, _ = adapt_engine_config(preset_config("kalshi_spot").to_dict(), FEEDS["coinbase"])
    tape = generate_synthetic(SyntheticConfig(days=0.05, seed=8))
    on, off = str(tmp_path / "on"), str(tmp_path / "off")
    e_on = _run(on, True, tape, cfg)
    e_off = _run(off, False, tape, cfg)
    # the normal accounts are identical with and without the experiment
    assert e_on.decision.bankroll == pytest.approx(e_off.decision.bankroll)
    assert e_on.shadow.bankroll == pytest.approx(e_off.shadow.bankroll)
    assert e_on._paper_config() == e_off._paper_config()
    assert not e_off.inverse and e_off.public_state()["paper"]["inverse"] is None
    fills = [json.loads(x) for x in open(f"{on}/paper_fills.jsonl")]
    by = {}
    for f in fills:
        if f["kind"] == "fill":
            by.setdefault(f["window_id"], {})[f["strategy"]] = f["side"]
    pairs = [w for w in by.values() if "model" in w and "model_inv" in w]
    assert pairs and all(w["model"] != w["model_inv"] for w in pairs)  # always the other side
    assert not any(k.endswith("_inv") for w in [json.loads(x) for x in open(f"{off}/paper_fills.jsonl")] for k in [w.get("strategy", "")])
    inv = e_on.public_state()["paper"]["inverse"]
    assert set(inv) == {"model_inv", "formula_inv"} and inv["model_inv"]["fills"] == len(pairs)
    # settled windows: when the model wins, its mirror loses
    st = [f for f in fills if f["kind"] == "settle"]
    pnl = {(f["strategy"], f["window_id"]): f["pnl"] for f in st}
    both = [w for (s, w) in pnl if s == "model" and ("model_inv", w) in pnl]
    assert both and all((pnl[("model", w)] > 0) != (pnl[("model_inv", w)] > 0) for w in both)
    # restart with the flag: mirror accounts continue; restart without it: they stay saved, untouched
    clock = SimClock(int(tape.regime_ts[0]), 1.0)
    mk = lambda inverse: LiveEngine(_BullModel(cfg), LiveConfig(out_dir=on, persist_paper=True, dashboard=False,  # noqa: E731
                                                                settlement_basis=False, inverse=inverse),
                                    clock, _FakeKalshi(clock, -1), kalshi_paper_config(), Recorder(on), engine_cfg=cfg)
    e2 = mk(False)
    assert "inverse" not in e2.load_paper()
    e2.save_paper()
    e3 = mk(True)
    assert "model_inv $" in e3.load_paper()
    assert e3.inverse["model_inv"].bankroll == pytest.approx(e_on.inverse["model_inv"].bankroll)
