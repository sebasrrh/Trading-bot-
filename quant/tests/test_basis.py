"""Coinbase vs Kalshi's index: strike-gap filter and probability correction."""

import asyncio
import glob
import gzip
import json
import math

import numpy as np
import pytest

from btc15m.basis import BasisTracker
from btc15m.composite import CompositeIndex, parse_mid
from btc15m.core import NS_PER_S, SPOT, window_id, window_start_ns
from btc15m.data_pipeline import SyntheticConfig, generate_synthetic
from btc15m.live_feed import FEEDS, RawMsg, SimClock, SimulatedExchange, next_seq
from btc15m.live_scorer import LiveConfig, LiveEngine, adapt_engine_config
from btc15m.recorder import Recorder, load_scored
from btc15m.state_engine import preset_config
from btc15m.validation_ev import kalshi_paper_config
from test_kalshi import _FakeKalshi
from test_parity import _StubModel


def test_basis_stats_guard_and_adjust():
    b = BasisTracker(guard_bps=20.0, min_n=4, prior_sd_bps=8.0)
    assert b.stats() == (0.0, 8.0, 0)
    for w, x in enumerate([3.0, 5.0, 4.0, 6.0, 4.0]):
        b.observe(w, 1e5 * math.exp(x * 1e-4), 1e5)
    b.observe(9, 1e5 * math.exp(60e-4), 1e5)  # our feed off in window 9
    assert b.blocked(9) and not b.blocked(0) and not b.blocked(42)
    mu, sd, n = b.stats()
    assert n == 5 and mu == pytest.approx(4.0) and sd == 2.0  # 1.4826 x MAD = 1.48, floored at 2 bps
    b.observe(0, 1.0, 1e5)  # one measurement per window
    assert b.current(0) == pytest.approx(3.0)
    vt = (10e-4) ** 2  # 10 bps of diffusion left
    # Coinbase reads ~4 bps above the index: a coin flip on Coinbase is below 50% on the index
    assert b.adjust(0.5, vt) < 0.5
    # the gap's spread pulls a confident probability towards 50%
    b2 = BasisTracker(min_n=99, prior_sd_bps=8.0)
    assert 0.5 < b2.adjust(0.9, vt) < 0.9 and b2.adjust(0.5, vt) == pytest.approx(0.5)
    assert b2.adjust(0.9, math.nan) == 0.9  # no variance: unchanged
    b3 = BasisTracker()
    b3.load_state(b.to_state())
    assert b3.b == b.b


class _Bull(_StubModel):
    def predict(self, cols):
        d = super().predict(cols)
        d["p_cal"] = np.array([0.9])
        d["var_total"] = np.array([(15e-4) ** 2])
        return d


class _GapKalshi(_FakeKalshi):
    """Publishes Kalshi's strike as our own strike moved by a few bps, and by
    60 bps in one window (as when our feed was off at the open)."""

    def __init__(self, clock, gap_wid):
        super().__init__(clock, flip_wid=-1)
        self.gap_wid, self.eng, self.published = gap_wid, None, {}

    async def run(self, stop):
        sent = set()
        while not stop.is_set():
            await asyncio.sleep(0.01)
            now = self.clock.now_ns()
            w = window_id(now)
            if self.eng is not None and w not in self.published and now - window_start_ns(w) > 5 * NS_PER_S:
                own = self.eng.state.strikes.own_strike(w)
                if own == own:
                    k = own * math.exp(-(60e-4 if w == self.gap_wid else 3e-4))
                    self.published[w] = k
                    self.emit(RawMsg(now, "kalshi", "kxs", json.dumps({"window_id": w, "ticker": f"T{w}", "floor_strike": k}), next_seq()))
            for wid, y in list(self.proxy.items()):
                if wid not in sent:
                    sent.add(wid)
                    self.on_result(wid, y, {"ticker": f"T{wid}"})


def test_strike_gap_filter_and_corrected_bets(tmp_path):
    cfg, _ = adapt_engine_config(preset_config("kalshi_spot").to_dict(), FEEDS["coinbase"])
    tape = generate_synthetic(SyntheticConfig(days=0.07, seed=8))
    out = str(tmp_path / "live")
    w0 = window_id(int(tape.regime_ts[0]))
    gap = w0 + 3

    async def run():
        clock = SimClock(int(tape.regime_ts[0]), speed=400.0)
        ref = {}

        async def venues(url):  # Kraken / Bitstamp / Gemini, 3 bps under Coinbase
            m = ref["eng"].state.settle.mid * math.exp(-3e-4)
            if "kraken" in url:
                return json.dumps({"error": [], "result": {"XXBTZUSD": {"a": [str(m + 0.5), "1", "1"], "b": [str(m - 0.5), "1", "1"]}}})
            return json.dumps({"bid": str(m - 0.5), "ask": str(m + 0.5)})

        lc = LiveConfig(cadence_s=1.0, dashboard=False, out_dir=out, persist_paper=True, composite_fetch=venues)
        fk = _GapKalshi(clock, gap)
        eng = LiveEngine(_Bull(cfg), lc, clock, fk, kalshi_paper_config(), Recorder(out), engine_cfg=cfg,
                         source={"kind": "live", "feed": "coinbase", "label": "COINBASE BTC-USD", "symbol": "BTC-USD"})
        eng.model_path = ""
        fk.eng = eng
        ref["eng"] = eng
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
        await eng.run([sim], sim, duration_s=90)
        return eng, fk

    eng, fk = asyncio.run(run())
    assert gap in fk.published and len(fk.published) >= 3
    fills = [json.loads(x) for x in open(f"{out}/paper_fills.jsonl")]
    model_fills = [f for f in fills if f["kind"] == "fill" and f["strategy"] == "model"]
    assert model_fills, "the bull model should still bet in normal windows"
    assert all(f["window_id"] in fk.published and f["window_id"] != gap for f in model_fills)
    for f in model_fills:  # the bet used the corrected probability
        assert f["p"] == f["p_cal_adj"] < 0.9 and f["kx_basis_bps"] == pytest.approx(3.0, abs=1e-6)
        # the correction comes from the live composite: Coinbase is 3 bps above it
        assert f["kx_basis_src"] == "composite" and f["kx_comp_n"] == 3
        assert f["kx_basis_mu_bps"] == pytest.approx(3.0, abs=1.5)  # the venues were polled a moment earlier
    live = load_scored(out)
    g = live[(live["window_id"] == gap) & (live["k_official"] == 1)]
    assert len(g) and g["safe_reasons"].str.contains("strike_gap").all()
    pre = live[(live["k_official"] == 0) & (live["is_warmed_up"] >= 1)]
    assert len(pre) and pre["safe_reasons"].str.contains("no_official_strike").all()
    assert eng._paper_config()["settlement_basis"]["guard_bps"] == 20.0
    st = json.load(open(f"{out}/paper_state.json"))
    assert st["basis"] and float(st["basis"]["coinbase"][str(gap)]) == pytest.approx(60.0, abs=1e-6)
    ps = eng.public_state()["paper"]["basis"]
    assert ps["n"] >= 2 and ps["guard_bps"] == 20.0
    assert ps["comp_n"] >= 2 and abs(ps["comp_median_bps"]) < 2.0  # composite strike ~ Kalshi's
    assert set(ps["venues"]) == {"kraken", "bitstamp", "gemini"}
    assert eng._paper_config()["composite"]["venues"] == ["bitstamp", "gemini", "kraken"]
    assert eng._paper_config()["decision"]["daily_dd_cap"] == 1.0  # no daily stop: runs until the bankroll is spent
    files = glob.glob(f"{out}/raw/*/*/composite.jsonl.gz")
    assert files and any('"cmp"' in ln for f in files for ln in gzip.open(f, "rt")), "composite replies are recorded"


def test_composite_parse_and_median():
    assert parse_mid("kraken", json.dumps({"error": [], "result": {"XXBTZUSD": {"a": ["101", "1", "1"], "b": ["99", "1", "1"]}}})) == 100.0
    assert parse_mid("gemini", json.dumps({"bid": "99.5", "ask": "100.5", "last": "1"})) == 100.0
    assert math.isnan(parse_mid("kraken", json.dumps({"error": ["EGeneral"], "result": {}})))
    clock = SimClock(10 * NS_PER_S, 1.0)
    c = CompositeIndex(clock, venues={"a": "", "b": "", "c": ""})
    now = 100 * NS_PER_S
    c.quotes = {"a": (now, 100.0), "b": (now, 100.2), "c": (now - 10 * NS_PER_S, 50.0)}  # c is stale
    assert c.value(now, 100.1) == (pytest.approx(100.1), 2)
    c.quotes["c"] = (now, 150.0)  # a bad print far from Coinbase is ignored
    assert c.value(now, 100.1)[1] == 2
    c.quotes = {}
    for k in range(60):
        c.tick((40 + k) * NS_PER_S + 1, 100.0)  # Coinbase alone: no other venue
    assert math.isnan(c.avg(99)) and c.avg(99, min_venues=0) == pytest.approx(100.0)
