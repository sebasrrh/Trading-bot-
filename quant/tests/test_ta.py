"""TA strategy (paper's technical-indicator classifiers): indicators, dataset,
training stages, and the live third paper strategy against Kalshi."""

import asyncio
import json
import math

import numpy as np
import pandas as pd
import pytest

from btc15m.core import NS_PER_S, SPOT, window_end_ns, window_id
from btc15m.data_pipeline import SyntheticConfig, generate_synthetic
from btc15m.live_feed import FEEDS, SimClock, SimulatedExchange
from btc15m.live_scorer import LiveConfig, LiveEngine, adapt_engine_config
from btc15m.recorder import Recorder
from btc15m.state_engine import preset_config
from btc15m.ta_strategy import (FEATURES, NS_MIN, TAArtifact, TAStrategy, TrainConfig, bars_frame, bars_from_trades,
                                build_dataset, indicator_frame, parse_candles, row_features, train)
from btc15m.validation_ev import kalshi_paper_config
from test_kalshi import _FakeKalshi
from test_parity import _StubModel


def _bars(closes, t0=10**12 * 60):
    t0 -= t0 % NS_MIN
    return {t0 + i * NS_MIN: (c, c + 1, c - 1, c, 1.0 + i % 3) for i, c in enumerate(closes)}


def test_indicators_match_their_formulas():
    rng = np.random.default_rng(1)
    closes = 50000 + np.cumsum(rng.normal(0, 5, 300))
    b = _bars(closes)
    df = bars_frame(b, min(b), max(b) + NS_MIN)
    ind = indicator_frame(df)
    c = df["c"]
    i = 250
    assert ind["sma10_rel"].iloc[i] == pytest.approx(math.log(c.iloc[i - 9:i + 1].mean() / c.iloc[i]))
    up = c.iloc[i - 19:i + 1].mean() + 2 * c.iloc[i - 19:i + 1].std(ddof=0)
    assert ind["bb_up_rel"].iloc[i] == pytest.approx(math.log(up / c.iloc[i]))
    ll, hh = df["l"].iloc[i - 13:i + 1].min(), df["h"].iloc[i - 13:i + 1].max()
    assert ind["stoch_k"].iloc[i] == pytest.approx(100 * (c.iloc[i] - ll) / (hh - ll))
    d = c.diff().iloc[i - 13:i + 1]
    rs = d.clip(lower=0).mean() / (-d).clip(lower=0).mean()
    assert ind["rsi14"].iloc[i] == pytest.approx(100 - 100 / (1 + rs))
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    assert ind["macd_rel"].iloc[i] == pytest.approx((e12 - e26).iloc[i] / c.iloc[i])
    # features at t use only bars that closed by t
    t = min(b) + 200 * NS_MIN
    f = row_features(ind, t, 50000.0, 10)
    assert f is not None and len(f) == len(FEATURES)
    assert f[FEATURES.index("dist_bps")] == pytest.approx(math.log(c.iloc[199] / 50000.0) * 1e4)
    changed = dict(b)
    changed[t] = (1.0, 1.0, 1.0, 1.0, 1.0)  # the minute starting at t is in the future
    f2 = row_features(indicator_frame(bars_frame(changed, min(b), max(b) + NS_MIN)), t, 50000.0, 10)
    assert np.allclose(f, f2, equal_nan=True)


def test_missing_minutes_carry_the_close():
    b = _bars([100.0, 101.0, 102.0])
    t = sorted(b)
    del b[t[1]]
    df = bars_frame(b, t[0], t[-1] + NS_MIN)
    assert df["c"].tolist() == [100.0, 100.0, 102.0] and df["v"].iloc[1] == 0.0
    assert parse_candles([[60, 1, 3, 2, 2.5, 7]]) == {60 * NS_PER_S: (2.0, 3.0, 1.0, 2.5, 7.0)}


def test_training_stages_run_on_synthetic_candles():
    tape = generate_synthetic(SyntheticConfig(days=3, seed=5))
    ds = build_dataset(bars_from_trades(tape), {}, horizons=(3, 10))
    cfg = TrainConfig(sizes=(80,), n_sel=40, n_val=40, n_test=40, max_val_iters=2, trials=3, startup_trials=2,
                      models=("dt", "rf"), horizons=(3, 10))
    art = train(ds, cfg, progress=False)
    assert art.h in (3, 10) and art.direction in ("up", "down") and art.model_name in ("dt", "rf")
    r = art.report["stage3"]
    assert r["n_oos"] > 0 and 0 <= r["brier_ta"] <= 1 and "fbeta_dist_only" in r


class _LinModel:
    """Deterministic in the features (so live == offline can be checked)."""

    def predict_proba(self, x):
        p = 0.75 + 0.05 * np.tanh(x[:, FEATURES.index("dist_z")])
        return np.stack([1 - p, p], axis=1)

    def predict(self, x):
        return np.ones(len(x), dtype=int)


def test_ta_live_third_strategy_against_kalshi(tmp_path):
    cfg, _ = adapt_engine_config(preset_config("kalshi_spot").to_dict(), FEEDS["coinbase"])
    tape = generate_synthetic(SyntheticConfig(days=0.09, seed=12))
    bars = bars_from_trades(tape)
    out = str(tmp_path / "live")
    w0 = window_id(int(tape.regime_ts[0]))
    offs = {w: 60000.0 for w in range(w0, w0 + 12)}
    art = TAArtifact(_LinModel(), "rf", {}, "up", 10, 100, (1.0, 0.0))

    def make(clock, fk):
        async def fetch(url):  # Coinbase candles: closed minutes in [start, end]
            q = dict(kv.split("=") for kv in url.split("?")[1].split("&"))
            to_ns = lambda s: int(pd.Timestamp(s).value)  # noqa: E731
            a, b = to_ns(q["start"]), to_ns(q["end"])
            now = clock.now_ns()
            return json.dumps([[k // NS_PER_S, v[2], v[1], v[0], v[3], v[4]] for k, v in bars.items()
                               if a <= k <= b and k + NS_MIN <= now])

        ta = TAStrategy(art, clock, None, fetch=fetch)
        ta.path, ta.sha = "stub", "0"
        lc = LiveConfig(cadence_s=1.0, dashboard=False, out_dir=out, persist_paper=True, settlement_basis=False)
        eng = LiveEngine(_StubModel(cfg), lc, clock, fk, kalshi_paper_config(), Recorder(out), engine_cfg=cfg,
                         source={"kind": "live", "feed": "coinbase", "label": "COINBASE BTC-USD", "symbol": "BTC-USD"}, ta=ta)
        eng.model_path = ""
        return eng, ta

    async def run():
        clock = SimClock(int(tape.regime_ts[0]), speed=600.0)
        fk = _FakeKalshi(clock, flip_wid=-1, strike_off=offs)
        eng, ta = make(clock, fk)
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
            await asyncio.sleep(0.5)
            eng.stop.set()

        asyncio.get_running_loop().create_task(stopper())
        await eng.run([sim], sim, duration_s=60)
        return eng, ta

    eng, ta = asyncio.run(run())
    fills = [json.loads(x) for x in open(f"{out}/paper_fills.jsonl")]
    ta_fills = [f for f in fills if f.get("strategy") == "ta" and f["kind"] == "fill"]
    assert ta_fills, "the TA strategy should have bet"
    for f in ta_fills:  # only in its minute (10 min before the close, first 45 s), YES (direction up)
        assert 555.0 <= f["tau_s"] <= 600.0 and f["side"] == "buy_yes"
    assert len({f["window_id"] for f in ta_fills}) == len(ta_fills)  # one bet per window
    settled = [f for f in fills if f.get("strategy") == "ta" and f["kind"] == "settle"]
    assert settled and eng.live_scores["fills_ta"] == len(ta_fills)
    assert eng.ta_engine.bankroll == pytest.approx(1000.0 + sum(f["pnl"] for f in settled))
    # live probability == the same features computed offline from all candles
    for f in ta_fills:  # same history span as the live call (history_min minutes before the decision)
        w = f["window_id"]
        t_dec = window_end_ns(w) - 10 * NS_MIN
        ind = indicator_frame(bars_frame(bars, t_dec - ta.history_min * NS_MIN, t_dec))
        x = row_features(ind, t_dec, offs[w], 10)
        assert f["p"] == pytest.approx(float(_LinModel().predict_proba(x.reshape(1, -1))[0, 1]), abs=1e-9)
    ps = eng.public_state()["paper"]
    assert ps["ta"]["bankroll"] == eng.ta_engine.bankroll and any(b["strategy"] == "ta" for b in ps["bets"])
    # persistence: same TA model -> restored; another TA model -> new TA account only
    clock2 = SimClock(int(tape.regime_ts[0]), 1.0)
    e2, _ = make(clock2, _FakeKalshi(clock2, -1))
    assert "restored" in e2.load_paper() and e2.ta_engine.bankroll == pytest.approx(eng.ta_engine.bankroll)
    e3, ta3 = make(clock2, _FakeKalshi(clock2, -1))
    ta3.sha = "1"
    msg = e3.load_paper()
    assert "TA strategy: new account" in msg and e3.ta_engine.bankroll == 1000.0
    assert e3.decision.bankroll == pytest.approx(eng.decision.bankroll)
