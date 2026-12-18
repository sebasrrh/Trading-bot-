"""Kalshi KXBTC15M paper trading: book parsing, fees, fills, the avg60
contract rule, official-result settlement, persistence, and parity."""

import asyncio
import json
import math

import numpy as np
import pytest

from btc15m.core import NS_PER_S, SPOT, window_end_ns, window_id, window_start_ns
from btc15m.data_pipeline import SyntheticConfig, generate_synthetic, load_recorded_events, replay
from btc15m.kalshi import kalshi_fee, parse_market, parse_orderbook
from btc15m.live_feed import FEEDS, RawMsg, SimClock, SimulatedExchange, next_seq, normalize_raw
from btc15m.live_scorer import LiveConfig, LiveEngine, adapt_engine_config
from btc15m.recorder import Recorder, load_scored
from btc15m.state_engine import StrikeTracker, preset_config
from btc15m.validation_ev import DecisionEngine, kalshi_paper_config
from test_parity import _same, _StubModel


def test_parse_orderbook_cents_and_dollars():
    cents = {"orderbook": {"yes": [[40, 10], [44, 25]], "no": [[50, 7], [53, 12]]}}
    b = parse_orderbook(cents)
    assert (b["yes_bid"], b["yes_bid_size"]) == (0.44, 25) and b["yes_ask"] == pytest.approx(0.47) and b["yes_ask_size"] == 12
    dollars = {"orderbook_fp": {"yes_dollars": [["0.4400", "25.00"]], "no_dollars": [["0.5300", "12.00"]]}}
    b2 = parse_orderbook(dollars)
    assert b2["yes_bid"] == 0.44 and b2["yes_ask"] == pytest.approx(0.47) and b2["yes_ask_size"] == 12.0
    empty = parse_orderbook({"orderbook": {"yes": None, "no": [[60, 3]]}})
    assert math.isnan(empty["yes_bid"]) and empty["yes_ask"] == pytest.approx(0.40)


def test_parse_market():
    m = parse_market({"ticker": "KXBTC15M-26DEC161600-00", "open_time": "2026-12-16T21:00:00Z",
                      "close_time": "2026-12-16T21:15:00Z", "status": "active", "result": "", "floor_strike": 101234.5})
    assert m.is_15m_window and m.close_ns == window_end_ns(m.window_id) and m.floor_strike == 101234.5


def test_kalshi_fee_rounds_up_per_order():
    assert kalshi_fee(0.50, 1) == 0.02  # 0.0175 -> 2c
    assert kalshi_fee(0.50, 100) == 1.75
    assert kalshi_fee(0.10, 3) == 0.02  # 0.0189 -> 2c
    assert kalshi_fee(0.5, 0) == 0.0


def test_kalshi_fills_whole_contracts_depth_and_fees():
    eng = DecisionEngine(kalshi_paper_config())
    ts = window_start_ns(2_000_000) + 100 * NS_PER_S
    d = eng.decide(0.70, 0.48, 0.50, 600.0, 2_000_000, ts, ask_size=7.0, bid_size=50.0)
    assert d.action == "buy_yes" and d.contracts == 7.0  # capped by the 7 contracts at the ask
    px = 0.50 + 0.005
    assert d.cost == pytest.approx(px + kalshi_fee(px, 7) / 7)
    assert d.edge == pytest.approx(0.70 - d.cost)
    # nothing resting at the touch => no fill
    d0 = DecisionEngine(kalshi_paper_config()).decide(0.70, 0.48, 0.50, 600.0, 2_000_000, ts, ask_size=0.0, bid_size=5.0)
    assert d0.action == "abstain" and d0.reason == "no_depth"
    # NO side takes the YES bid's size
    dn = DecisionEngine(kalshi_paper_config()).decide(0.20, 0.48, 0.50, 600.0, 2_000_000, ts, ask_size=50.0, bid_size=3.0)
    assert dn.action == "buy_no" and dn.contracts == 3.0


def test_paper_state_roundtrip():
    a = DecisionEngine(kalshi_paper_config())
    ts = window_start_ns(2_000_000) + 100 * NS_PER_S
    a.fill(a.decide(0.7, 0.48, 0.5, 600, 2_000_000, ts, ask_size=5, bid_size=5), 2_000_000, ts, 0.7)
    b = DecisionEngine(kalshi_paper_config())
    b.load_state(json.loads(json.dumps(a.to_state())))
    assert b.open == a.open and b.bankroll == a.bankroll
    assert b.settle(2_000_000, 1, ts) == a.settle(2_000_000, 1, ts) > 0


def test_avg60_strike_and_settlement():
    st = StrikeTracker("avg60", True, 2.0)
    W = window_start_ns(window_id(1_800_000_000 * NS_PER_S)) + 900 * NS_PER_S  # a window boundary
    # one trade per second at price = second index (relative), during the minute before W
    for i in range(-1000, 5):
        st.on_trade(W + i * NS_PER_S + 500_000_000, 100.0 + i)
    wid = window_id(W)
    # sample at second m = last trade before m: trade at m-1+0.5 => price 100 + (m - W_s - 1)
    expect = np.mean([100.0 + j - 1 for j in range(-59, 1)])
    assert st.strike(wid) == pytest.approx(expect)
    # the previous window's settlement average is this window's strike
    st.on_time(W + 3 * NS_PER_S)
    (rec,) = st.drain()
    assert rec["window_id"] == wid - 1 and rec["S_T"] == pytest.approx(expect) and rec["K_settle"] == st.strike(wid - 1)
    assert rec["y"] == 1  # rising prices
    # no trades for a while: past seconds keep the last price (after the grace)
    st2 = StrikeTracker("avg60", True, 2.0)
    st2.on_trade(W - 200 * NS_PER_S, 50.0)
    assert math.isnan(st2.strike(wid))
    st2.on_time(W + 3 * NS_PER_S)
    assert st2.strike(wid) == 50.0


class _FakeKalshi:
    """Quotes + official results like KalshiQuotes, without HTTP. The official
    result is the opposite of the proxy for one window, to prove positions
    settle on Kalshi's outcome."""

    name = "kalshi"

    def __init__(self, clock, flip_wid, strike_off=None):
        self.clock, self.flip_wid = clock, flip_wid
        self.on_result = None
        self.emit = None
        # strike_off: window_id -> published strike (like Kalshi's floor_strike)
        self.strike_off = strike_off or {}
        self.book = {"ticker": "KXBTC15M-TEST"}
        self.proxy = {}

    def quote(self, snap, pred):
        return (0.40, 0.42)

    def sizes(self, snap):
        return (100.0, 100.0)

    def status(self, now):
        return {"ticker": "KXBTC15M-TEST"}

    async def run(self, stop):
        sent, ks = set(), set()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = self.clock.now_ns()
            w = window_id(now)
            # published a few seconds after the window opens, as on Kalshi
            if self.emit and w in self.strike_off and w not in ks and now - window_start_ns(w) > 5 * NS_PER_S:
                ks.add(w)
                self.emit(RawMsg(now, "kalshi", "kxs", json.dumps({"window_id": w, "ticker": f"T{w}", "floor_strike": self.strike_off[w]}), next_seq()))
            for wid, y in list(self.proxy.items()):
                if wid not in sent:
                    sent.add(wid)
                    self.on_result(wid, 1 - y if wid == self.flip_wid else y, {"ticker": f"T{wid}", "floor_strike": 1.0})


class _BullModel(_StubModel):
    def predict(self, cols):
        d = super().predict(cols)
        d["p_cal"] = np.array([0.9])
        d["p_base"] = np.array([0.5])
        return d


def test_kalshi_engine_official_settlement_and_parity(tmp_path):
    cfg, _ = adapt_engine_config(preset_config("kalshi_spot").to_dict(), FEEDS["coinbase"])
    assert cfg.strike_rule == "avg60"
    model = _BullModel(cfg)
    tape = generate_synthetic(SyntheticConfig(days=0.05, seed=8))
    out = str(tmp_path / "live")

    async def run():
        clock = SimClock(int(tape.regime_ts[0]), speed=400.0)
        lc = LiveConfig(cadence_s=1.0, dashboard=False, out_dir=out, persist_paper=True, settlement_basis=False)
        first = window_id(int(tape.regime_ts[0]))
        fk = _FakeKalshi(clock, flip_wid=first + 2)
        eng = LiveEngine(model, lc, clock, fk, kalshi_paper_config(), Recorder(out), engine_cfg=cfg,
                         source={"kind": "live", "feed": "coinbase", "label": "COINBASE BTC-USD", "symbol": "BTC-USD"})
        eng.model_path = ""
        orig = eng._on_settlement

        def spy(s):  # the fake exchange announces Kalshi's result once our proxy settles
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
        return eng, fk

    eng, fk = asyncio.run(run())
    rows = [json.loads(x) for x in open(f"{out}/settlements.jsonl")]
    traded = [r for r in rows if r.get("pnl")]
    assert traded, "the bull model should have bought YES at 42c"
    flip = [r for r in rows if r["window_id"] == fk.flip_wid]
    assert flip and flip[0]["y_official"] == 1 - flip[0]["y"] and flip[0]["agree"] == 0
    assert flip[0]["y_settled"] == flip[0]["y_official"]
    for r in traded:  # every paper position settled on the official outcome
        assert r["y_settled"] == r["y_official"]
    fills = [json.loads(x) for x in open(f"{out}/paper_fills.jsonl")]
    assert {f["kind"] for f in fills} == {"fill", "settle"} and all(f["contracts"] == int(f["contracts"]) for f in fills)
    st = json.load(open(f"{out}/paper_state.json"))
    assert st["model"]["bankroll"] == pytest.approx(eng.decision.bankroll)
    ps = eng.public_state()
    assert ps["paper"]["model"] == eng.decision.bankroll and ps["live_scores"]["n_official"] >= 2
    # the dashboard's bet list: side, stake and result of every paper bet, newest first
    bets = ps["paper"]["bets"]
    n_fill = sum(f["kind"] == "fill" for f in fills)
    assert len(bets) == min(n_fill, 50) and bets[0]["ts"] >= bets[-1]["ts"]
    for b in bets:
        assert b["side"] in ("buy_yes", "buy_no") and b["stake"] == pytest.approx(b["contracts"] * b["price"])
        assert b["status"] in ("open", "won", "lost", "void")
    settled = {(f["strategy"], f["window_id"]): f["pnl"] for f in fills if f["kind"] == "settle"}
    for b in bets:
        if b["status"] in ("won", "lost"):
            assert b["pnl"] == pytest.approx(settled[(b["strategy"], b["window_id"])])
    assert any(b["status"] in ("won", "lost") for b in bets)
    # after a restart the list is rebuilt from paper_fills.jsonl
    clock2 = SimClock(int(tape.regime_ts[0]), 1.0)
    eng2 = LiveEngine(model, LiveConfig(out_dir=out, persist_paper=True, dashboard=False, settlement_basis=False), clock2, _FakeKalshi(clock2, -1), kalshi_paper_config(), Recorder(out), engine_cfg=cfg,
                      source=eng.source)
    eng2.model_path = ""
    assert "restored" in eng2.load_paper()
    assert [(b["window_id"], b["status"]) for b in eng2.public_state()["paper"]["bets"]] == [(b["window_id"], b["status"]) for b in bets]

    # features: still live == replay (Kalshi records are in the raw log but never reach the state)
    live = load_scored(out)
    snaps, _ = replay(load_recorded_events(out), preset_config(f"{out}/run_info.json"), 1.0)
    j = live.merge(snaps, on="ts", suffixes=("_live", "_rep"))
    covered = live[live["ts"] <= snaps["ts"].max()]
    assert len(j) == len(covered) == len(snaps) and (live["tau_eff_s"].notna()).all()
    for c in snaps.columns:
        if c != "ts":
            assert _same(j[c + "_live"].astype(float), j[c + "_rep"]).all(), c


def test_paper_state_refuses_changed_rules(tmp_path):
    out = str(tmp_path)
    cfg = preset_config("kalshi_spot")
    clock = SimClock(10**18, 1.0)
    mk = lambda dc: LiveEngine(_StubModel(cfg), LiveConfig(out_dir=out, persist_paper=True, dashboard=False, settlement_basis=False), clock,
                               _FakeKalshi(clock, -1), dc, Recorder(out), engine_cfg=cfg)
    e1 = mk(kalshi_paper_config())
    e1.decision.bankroll = 1234.0
    e1.save_paper()
    e2 = mk(kalshi_paper_config())
    assert "restored" in e2.load_paper() and e2.decision.bankroll == 1234.0
    e3 = mk(kalshi_paper_config(edge_threshold=0.01))
    with pytest.raises(SystemExit):
        e3.load_paper()


def test_real_kalshi_format_deci_cent():
    """Shape seen from the real API (Dec 2026): orderbook_fp, deci-cent prices, fractional sizes."""
    from btc15m.kalshi import parse_market, parse_orderbook
    ob = {"orderbook_fp": {
        "no_dollars": [["0.0010", "2357506.05"], ["0.9900", "901.00"], ["0.9910", "2470.87"]],
        "yes_dollars": [["0.0010", "1141667.93"], ["0.0070", "1430.80"], ["0.0080", "366.71"]]}}
    b = parse_orderbook(ob)
    assert abs(b["yes_bid"] - 0.008) < 1e-12 and abs(b["yes_bid_size"] - 366.71) < 1e-9
    assert abs(b["yes_ask"] - 0.009) < 1e-12 and abs(b["yes_ask_size"] - 2470.87) < 1e-9
    m = parse_market({"ticker": "KXBTC15M-26DEC161730-30", "open_time": "2026-12-16T22:15:00Z",
                      "close_time": "2026-12-16T22:30:00Z", "status": "active", "floor_strike": 44040.1})
    assert m.is_15m_window and m.floor_strike == 44040.1



def test_official_strike_event_and_tracker():
    ev = normalize_raw(RawMsg(5, "kalshi", "kxs", json.dumps({"window_id": 7, "ticker": "T", "floor_strike": 44040.1}), 1))
    assert len(ev) == 1 and ev[0].window_id == 7 and ev[0].strike == 44040.1
    tr = StrikeTracker("avg60", True, 2.0)
    assert math.isnan(tr.strike(7))
    tr.set_official(7, 44040.1)
    assert tr.strike(7) == 44040.1 and math.isnan(tr.own_strike(7))


def test_kalshi_official_strike_used_live_and_in_replay(tmp_path):
    """Kalshi's published strike replaces ours from the moment it arrives, and
    replaying the recording gives the same snapshots bit for bit."""
    cfg, _ = adapt_engine_config(preset_config("kalshi_spot").to_dict(), FEEDS["coinbase"])
    tape = generate_synthetic(SyntheticConfig(days=0.04, seed=11))
    out = str(tmp_path / "live")
    w0 = window_id(int(tape.regime_ts[0]))
    offs = {w: 60000.0 + 7.5 * (w - w0) for w in range(w0, w0 + 8)}

    async def run():
        clock = SimClock(int(tape.regime_ts[0]), speed=400.0)
        lc = LiveConfig(cadence_s=1.0, dashboard=False, out_dir=out, persist_paper=True, composite=False)
        fk = _FakeKalshi(clock, flip_wid=-1, strike_off=offs)
        eng = LiveEngine(_StubModel(cfg), lc, clock, fk, kalshi_paper_config(), Recorder(out), engine_cfg=cfg,
                         source={"kind": "live", "feed": "coinbase", "label": "COINBASE BTC-USD", "symbol": "BTC-USD"})
        eng.model_path = ""
        orig = eng._on_settlement

        def spy(st):
            fk.proxy[int(st["window_id"])] = int(st["y"])
            orig(st)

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

    eng = asyncio.run(run())
    assert eng._paper_config()["strike"] == "kalshi_official"
    live = load_scored(out)
    off = live[live["k_official"] == 1]
    assert len(off) > 100 and (off["K"] == off["window_id"].map(offs)).all()
    # before the strike is published the window runs on our own avg60 strike
    first = live[(live["window_id"] == w0 + 1) & (live["elapsed_s"] < 4)]
    assert len(first) and (first["k_official"] == 0).all()
    rows = [json.loads(x) for x in open(f"{out}/settlements.jsonl")]
    done = [r for r in rows if r.get("k_official")]
    assert done and all(r["K_settle"] == offs[r["window_id"]] and r["K_own"] != r["K_settle"] for r in done)
    assert all(r["y"] == int(r["S_T"] >= r["K_settle"]) for r in done)
    # parity: the recorded strike events reproduce every snapshot column
    snaps, _ = replay(load_recorded_events(out), preset_config(f"{out}/run_info.json"), 1.0)
    j = live.merge(snaps, on="ts", suffixes=("_live", "_rep"))
    assert len(j) == len(live[live["ts"] <= snaps["ts"].max()]) == len(snaps)
    for c in snaps.columns:
        if c != "ts":
            assert _same(j[c + "_live"].astype(float), j[c + "_rep"]).all(), c
