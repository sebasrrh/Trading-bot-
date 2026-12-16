"""Training-serving parity.

1. Query invariance: features at common timestamps are identical whether the
   state is snapshotted every 1 s or every 5 s (queries are pure).
2. Live == replay: run the live engine against the simulated Binance-format
   exchange (diff depth, injected gaps and REST resyncs), then replay its
   recorded raw stream through data_pipeline.replay. Every feature of every
   live snapshot must be bit-identical.
"""

import asyncio
import types

import numpy as np

from btc15m.data_pipeline import SyntheticConfig, generate_synthetic, load_recorded_events, replay
from btc15m.live_feed import SimClock, SimulatedExchange
from btc15m.live_scorer import DiffusionProxyQuotes, LiveConfig, LiveEngine
from btc15m.recorder import Recorder, load_scored
from btc15m.state_engine import EngineConfig, preset_config
from btc15m.validation_ev import DecisionConfig


def _same(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return (a == b) | (np.isnan(a) & np.isnan(b))


def test_query_invariance():
    cfg = preset_config("synthetic")
    tape = generate_synthetic(SyntheticConfig(days=0.04, seed=3))
    s1, _ = replay(tape.iter_events(), cfg, 1.0)
    s5, _ = replay(tape.iter_events(), cfg, 5.0)
    j = s5.merge(s1, on="ts", suffixes=("_5", "_1"))
    assert len(j) == len(s5)
    for c in s5.columns:
        if c != "ts":
            assert _same(j[c + "_5"], j[c + "_1"]).all(), c


class _StubModel:
    """predict() / fb.matrix() stand-ins: parity concerns features only."""

    def __init__(self, cfg: EngineConfig):
        self.engine_cfg = cfg.to_dict()
        self.fb = types.SimpleNamespace(matrix=lambda cols: np.array([[v[0] for v in cols.values()]]))

    def predict(self, cols):
        return {"p_base": np.array([0.5]), "p_cal": np.array([0.5]), "p_raw": np.array([0.5]), "p_linear": np.array([0.5]), "z": np.array([0.0]), "sigma_ann": np.array([0.5])}


def test_live_equals_replay(tmp_path):
    cfg = preset_config("synthetic")
    model = _StubModel(cfg)
    tape = generate_synthetic(SyntheticConfig(days=0.03, seed=5))
    out = str(tmp_path / "live")

    async def run():
        clock = SimClock(int(tape.regime_ts[0]), speed=400.0)
        lc = LiveConfig(cadence_s=1.0, dashboard=False, out_dir=out)
        eng = LiveEngine(model, lc, clock, DiffusionProxyQuotes(), DecisionConfig(), Recorder(out))
        sim = SimulatedExchange(tape, clock, gap_prob=0.01, seed=2)
        eng.feed_stats = sim.stats

        async def stopper():
            while not sim.done:
                await asyncio.sleep(0.05)
            await asyncio.sleep(0.3)
            eng.stop.set()

        asyncio.get_running_loop().create_task(stopper())
        await eng.run([sim], sim, duration_s=60)
        return eng, sim

    eng, sim = asyncio.run(run())
    assert sim.dropped > 0 and eng.state.settle.sync.resyncs > 1  # gaps really exercised
    live = load_scored(out)
    snaps, _ = replay(load_recorded_events(out), cfg, 1.0)
    j = live.merge(snaps, on="ts", suffixes=("_live", "_rep"))
    # live may add idle-timeout snapshots after the very last message; replay
    # only snapshots ahead of a following event. Everything else must match.
    covered = live[live["ts"] <= snaps["ts"].max()]
    assert len(live) > 1000 and len(j) == len(covered) == len(snaps)
    for c in snaps.columns:
        if c != "ts":
            a = j[c + "_live"].astype(float)
            assert _same(a, j[c + "_rep"]).all(), c
