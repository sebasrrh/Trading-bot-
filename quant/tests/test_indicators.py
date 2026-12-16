import math

import numpy as np
from scipy.special import ndtr

from btc15m.quant_indicators import (
    VPIN, EWRegression, GridSampler, KyleLambda, LeeReady, RealizedVariance, TimeBuckets,
    digital_up_prob, ofi_increment, touch_prob, weighted_microprice,
)

S = 1_000_000_000


def test_ofi_cases():
    # bid price up: full new bid size counts as buy pressure
    assert ofi_increment(101, 5, 102, 3, 100, 4, 102, 3) == 5
    # same prices, bid size +2, ask size -1  => +2 + 1
    assert ofi_increment(100, 6, 101, 2, 100, 4, 101, 3) == 3
    # ask price down: new ask size is sell pressure
    assert ofi_increment(100, 4, 100.5, 7, 100, 4, 101, 3) == -7


def test_bipower_is_jump_robust():
    rng = np.random.default_rng(0)
    rv = RealizedVariance(5.0, (300, 900, 3600))
    r = rng.standard_normal(720) * 1e-4
    r[400] = 50e-4  # one large jump
    for x in r:
        rv.push(x)
    rv_rate, bpv_rate, med_rate, n = rv.stats(2)
    true_rate = 1e-8 / 5.0
    assert rv_rate > 3 * true_rate  # RV absorbs the jump
    assert abs(bpv_rate / true_rate - 1) < 0.25
    assert abs(med_rate / true_rate - 1) < 0.25


def test_vpin_extremes():
    v = VPIN(1.0, n_buckets=10)
    for i in range(30):
        v.on_trade(i * S, 0.5, +1)
    assert abs(v.vpin() - 1.0) < 1e-12
    v2 = VPIN(1.0, n_buckets=10)
    for i in range(40):
        v2.on_trade(i * S, 0.5, +1 if i % 2 else -1)
    assert v2.vpin() < 1e-12


def test_kyle_recovers_lambda():
    rng = np.random.default_rng(1)
    k = KyleLambda(1.0, half_life_bars=1e9)
    lp = math.log(60000)
    for i in range(3000):
        q = rng.standard_normal() * 0.5
        k.on_trade(i * S + 1, q)
        lp += (12.0 * q + rng.standard_normal() * 2.0) * 1e-4
        k.on_mid(i * S + 2, lp)
    assert abs(k.reg.slope() - 12.0) < 0.5


def test_time_buckets_pure_query():
    tb = TimeBuckets(1.0, 60.0, 1)
    for i in range(100):
        tb.add(i * S, (1.0,))
    assert tb.window(100 * S - 1, 10)[0] == 10
    assert tb.window(105 * S, 10)[0] == 4  # buckets 96..105; stale buckets drop out at query time
    assert tb.window(500 * S, 10)[0] == 0
    assert tb.window(100 * S - 1, 10)[0] == 10  # queries never mutate


def test_grid_sampler_previous_tick():
    g = GridSampler(5.0, max_fill=100)
    assert g.update(0, 0.0) == (None, 0)
    assert g.update(2 * S, 0.1) == (None, 0)
    r, n = g.update(17 * S, 0.3)  # closes [0,5) with last price 0.1, then 2 empty
    assert abs(r - 0.1) < 1e-15 and n == 2


def test_lee_ready():
    lr = LeeReady()
    assert lr.classify(101, 100.5) == 1
    assert lr.classify(100, 100.5) == -1
    assert lr.classify(100.5, 100.5) == 1  # uptick from 100


def test_digital_prior():
    lm, v = 0.001, 4e-6
    p = digital_up_prob(lm, v)
    assert abs(p - ndtr((lm - 0.5 * v) / math.sqrt(v))) < 1e-12
    # negative skew raises ATM up-probability (median above mean)
    assert digital_up_prob(0.0, v, skew_tau=-0.5) > digital_up_prob(0.0, v)
    # settlement noise pulls probabilities toward 1/2
    assert digital_up_prob(lm, v, noise_var=v) < p
    assert abs(touch_prob(0.0, v) - 1.0) < 1e-12


def test_microprice():
    assert weighted_microprice(100, 9, 101, 1) == 100.9


def test_ew_regression_tstat():
    rng = np.random.default_rng(2)
    r = EWRegression()
    for _ in range(2000):
        x = rng.standard_normal()
        r.update(x, 3 * x + rng.standard_normal(), 1.0)
    assert abs(r.slope() - 3) < 0.1 and r.tstat() > 50 and 0.85 < r.r2() < 0.95
