"""LOB events, Base Imbalance, and the least-squares multivariate Hawkes fit."""

import math

import numpy as np
import pytest

from btc15m.lob_hawkes import decile_pcc, fit_mhp, intensity
from btc15m.state_engine import VenueConfig, VenueState, EngineConfig, base_imbalance


def _simulate(mu, alpha, beta, T, seed=0):
    """Ogata thinning for an exponential-kernel MHP."""
    rng = np.random.default_rng(seed)
    J = len(mu)
    ev = [[] for _ in range(J)]
    t, g = 0.0, np.zeros(J)  # g[i] = sum exp(-beta (t - t_k)) over type-i events
    while True:
        lam_bar = float((mu + alpha @ g).sum())
        w = rng.exponential(1.0 / lam_bar)
        t += w
        if t >= T:
            break
        g *= math.exp(-beta * w)
        lam = mu + alpha @ g
        u = rng.uniform(0, lam_bar)
        if u < lam.sum():
            j = int(np.searchsorted(np.cumsum(lam), u))
            ev[j].append(t)
            g[j] += 1.0
    return [np.array(e) for e in ev]


def test_mhp_least_squares_recovers_excitation():
    mu = np.array([0.5, 0.3])
    alpha = np.array([[0.8, 0.0], [1.2, 0.4]])  # type 0 excites type 1 strongly; 1 never excites 0
    beta = 2.0
    T = 4000.0
    ev = _simulate(mu, alpha, beta, T)
    m, a, b, _ = fit_mhp(ev, T, betas=(1.0, 2.0, 5.0), l1=1e-4, dt=0.02, iters=500)
    assert b == 2.0
    assert m == pytest.approx(mu, abs=0.12)
    assert a / b == pytest.approx(alpha / beta, abs=0.1)  # branching ratios
    lam = intensity(m, a, b, ev, T / 2)
    assert lam.shape == (2,) and (lam > 0).all()


def test_base_imbalance_formula():
    bids = [100.0, 99.0, 98.0, 97.0, 96.0]  # spread over 4.0
    asks = [101.0, 101.5, 102.0, 102.5, 103.0]  # spread over 2.0
    assert base_imbalance(bids, asks, 5) == pytest.approx((4.0 - 2.0) / (4.0 + 2.0))
    assert math.isnan(base_imbalance(bids[:3], asks, 5))


def test_decile_pcc_finds_monotone_relation_in_noise():
    rng = np.random.default_rng(3)
    x = rng.normal(size=20000)
    y = -0.05 * x + rng.normal(size=20000)
    raw, dec, n = decile_pcc(x, y)
    assert -0.1 < raw < 0 and dec < -0.9 and n == 20000


def test_lob_event_classification():
    vc = VenueConfig(name="spot", tob_source="book", depth_mode=None, vpin_bucket_volume=10.0)
    vs = VenueState(vc, EngineConfig(venues={"spot": vc}))
    vs.event_log = []
    vs._set_tob(1, 100.0, 1.0, 101.0, 1.0)
    vs._set_tob(2, 100.0, 2.0, 101.0, 1.0)  # bid size up: liquidity +, buy pressure
    vs._set_tob(3, 100.0, 2.0, 101.0, 0.5)  # ask size down: liquidity -, buy pressure
    vs._set_tob(4, 100.5, 1.0, 101.0, 0.5)  # mid up
    vs._set_tob(5, 100.0, 1.0, 101.0, 3.0)  # mid down
    assert [c for _, c, _ in vs.event_log] == [("l+", "b"), ("l-", "b"), ("c+",), ("c-",)]
    out = {}
    vs.features(6, out)
    assert abs(out["spot_hk_mid_imb_10"]) < 0.2  # one up, one down
    assert out["spot_hk_press_imb_60"] > 0.99  # only buy pressure so far
