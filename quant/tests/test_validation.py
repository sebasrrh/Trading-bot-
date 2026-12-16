import numpy as np
import pandas as pd

from btc15m.models_calibration import ProbabilityModel, time_split_windows
from btc15m.validation_ev import DecisionConfig, DecisionEngine, PurgedWalkForwardCV, murphy_decomposition


def test_purged_walk_forward():
    w = np.repeat(np.arange(100), 10)
    cv = PurgedWalkForwardCV(n_splits=4, purge_windows=2)
    n = 0
    for tr, te in cv.split(w):
        n += 1
        assert not (tr & te).any()
        assert w[tr].max() < w[te].min() - 2  # purge gap, no future data in train
        assert len(np.unique(w[te])) * 10 == te.sum()  # whole windows only
    assert n == 4


def test_time_split_purges():
    w = np.repeat(np.arange(20), 3)
    a, b, c = time_split_windows(w, [0.5, 0.25, 0.25], purge=1)
    assert w[a].max() + 1 < w[b].min() and w[b].max() + 1 < w[c].min()


def test_murphy_identity():
    rng = np.random.default_rng(0)
    p = (np.floor(rng.random(5000) * 10) + 0.5) / 10  # constant within bins => exact
    y = (rng.random(5000) < p).astype(float)
    m = murphy_decomposition(p, y)
    assert abs(m["residual"]) < 1e-12


def test_decision_kelly_and_caps():
    e = DecisionEngine(DecisionConfig(edge_threshold=0.02, slippage=0.0, taker_fee_coef=0.0, kelly_alpha=0.5, max_frac_per_window=0.05))
    d = e.decide(0.70, 0.48, 0.50, 300, 1, 0)
    assert d.action == "buy_yes" and abs(d.edge - 0.20) < 1e-12
    assert abs(d.frac - 0.05) < 1e-12  # 0.5 * (0.7-0.5)/(1-0.5) = 0.2, capped at 0.05
    e.fill(d, 1, 0, 0.7)
    assert e.decide(0.70, 0.48, 0.50, 300, 1, 1).reason == "window_cap"
    assert e.decide(0.20, 0.48, 0.50, 300, 2, 1).action == "buy_no"
    assert e.decide(0.51, 0.48, 0.50, 300, 3, 1).reason == "edge_below_threshold"
    assert e.decide(0.9, 0.48, 0.50, 5, 4, 1).reason == "tau_gate"
    e.settle(1, 0, 2)  # lose 5% of bankroll
    assert abs(e.bankroll - 950) < 1e-9


def test_mirror_flips_outcome():
    m = ProbabilityModel({})
    d = pd.DataFrame({"S": [100.0], "K": [99.0], "logm": [np.log(100 / 99.0)], "S_T": [101.0], "y": [1.0], "perp_svi_60": [0.3], "spot_spread_bps": [1.0]})
    e = m._mirror(d).iloc[1]
    assert e["y"] == 0.0 and e["perp_svi_60"] == -0.3 and e["spot_spread_bps"] == 1.0
    assert abs(e["logm"] + d["logm"][0]) < 1e-15
