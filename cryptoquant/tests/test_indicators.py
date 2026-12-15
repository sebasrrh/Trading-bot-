from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from tests.synth import synthetic_15m

from cryptoquant.indicators import core as ind


@pytest.fixture(scope="module")
def bars() -> pd.DataFrame:
    return synthetic_15m(3000, seed=11)


# ----------------------------------------------------------------- reference values


def _talib() -> Any:
    """TA-Lib is an optional, independent reference implementation (dev extra)."""
    return pytest.importorskip("talib")


def _same(a: pd.Series | np.ndarray, b: np.ndarray, tol: float = 1e-8) -> None:
    x = np.asarray(a, dtype=float)
    y = np.asarray(b, dtype=float)
    assert np.array_equal(np.isnan(x), np.isnan(y)), "warm-up alignment differs"
    np.testing.assert_allclose(x[~np.isnan(x)], y[~np.isnan(y)], rtol=tol, atol=tol)


def test_matches_talib(bars: pd.DataFrame) -> None:
    ta = _talib()
    h, lo, c = bars["high"], bars["low"], bars["close"]
    _same(ind.ema(c, 50), ta.EMA(c, 50))
    _same(ind.ema(c, 200), ta.EMA(c, 200))
    _same(ind.rsi(c, 14), ta.RSI(c, 14))
    m = ind.macd(c, 12, 26, 9)
    ref = ta.MACD(c, 12, 26, 9)
    _same(m["macd"], ref[0])
    _same(m["macd_signal"], ref[1])
    _same(m["macd_hist"], ref[2])
    _same(ind.atr(h, lo, c, 14), ta.ATR(h, lo, c, 14))
    a = ind.adx(h, lo, c, 14)
    _same(a["adx"], ta.ADX(h, lo, c, 14))
    _same(a["plus_di"], ta.PLUS_DI(h, lo, c, 14))
    _same(a["minus_di"], ta.MINUS_DI(h, lo, c, 14))
    b = ind.bollinger(c, 20, 2.0)
    up, mid, low = ta.BBANDS(c, 20, 2.0, 2.0, 0)
    _same(b["bb_upper"], up, tol=1e-6)
    _same(b["bb_mid"], mid, tol=1e-6)
    _same(b["bb_lower"], low, tol=1e-6)


# ----------------------------------------------------------------- hand-checked cases


def test_ema_seed_is_sma() -> None:
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    out = ind.ema(s, 3)
    assert out.iloc[:2].isna().all()
    assert out.iloc[2] == pytest.approx(2.0)
    assert out.iloc[3] == pytest.approx(0.5 * 4 + 0.5 * 2.0)


def test_rsi_extremes_and_flat() -> None:
    up = pd.Series(np.arange(1.0, 40.0))
    assert ind.rsi(up, 14).iloc[-1] == pytest.approx(100.0)
    down = pd.Series(np.arange(40.0, 1.0, -1.0))
    assert ind.rsi(down, 14).iloc[-1] == pytest.approx(0.0)
    flat = pd.Series(np.full(30, 5.0))
    out = ind.rsi(flat, 14)
    assert out.iloc[:14].isna().all()
    assert (out.iloc[14:] == 50.0).all()


def test_relative_volume_excludes_current_bar() -> None:
    v = pd.Series([1.0, 1.0, 1.0, 4.0])
    out = ind.relative_volume(v, 3)
    assert out.iloc[3] == pytest.approx(4.0)
    assert out.iloc[:3].isna().all()


def test_vwap_resets_each_utc_day() -> None:
    day = ind.DAY_MS
    t = pd.Series([day - 900_000, day, day + 900_000], dtype="int64")
    h = pd.Series([10.0, 20.0, 30.0])
    out = ind.session_vwap(t, h, h, h, pd.Series([1.0, 1.0, 3.0]))
    assert out.iloc[0] == pytest.approx(10.0)
    assert out.iloc[1] == pytest.approx(20.0)  # new session ignores the previous day
    assert out.iloc[2] == pytest.approx((20.0 + 90.0) / 4.0)


def test_breakout_uses_previous_bars_only() -> None:
    high = pd.Series([1.0, 2.0, 3.0, 3.0, 5.0])
    close = pd.Series([1.0, 2.0, 3.0, 3.0, 4.0])
    out = ind.breakout_up(high, close, 2)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == 1.0  # close 3 > max(1, 2)
    assert out.iloc[3] == 0.0  # close 3 not > max(2, 3)
    assert out.iloc[4] == 1.0  # close 4 > max(3, 3) even though own high is 5


def test_pivot_confirmed_k_bars_later() -> None:
    # Pivot highs at bars 2 (10) and 6 (12); pivot lows at bars 4 (2) and 8 (4).
    high = pd.Series([5, 6, 10, 7, 6, 8, 12, 9, 8, 9, 10], dtype=float)
    low = pd.Series([4, 4, 5, 3, 2, 3, 5, 5, 4, 6, 7], dtype=float)
    out = ind.pivot_structure(high, low, k=2)
    assert np.isnan(out["last_pivot_high"].iloc[3])
    assert out["last_pivot_high"].iloc[4] == 10.0  # bar 2 confirmed at bar 4
    assert out["last_pivot_high"].iloc[8] == 12.0  # bar 6 confirmed at bar 8
    assert out["last_pivot_low"].iloc[6] == 2.0
    assert np.isnan(out["structure"].iloc[9])  # only one confirmed low before bar 10
    assert out["structure"].iloc[10] == 1.0  # HH (12>10) and HL (4>2)


def test_gap_flags() -> None:
    t = pd.Series([0, 60_000, 120_000, 300_000, 360_000, 420_000], dtype="int64")
    out = ind.gap_flags(t, 60_000, 2)
    assert out["gap_before"].tolist() == [False, False, False, True, False, False]
    assert out["gap_in_window"].tolist() == [False, False, False, True, True, False]


def test_taker_ratio_and_delta() -> None:
    v = pd.Series([10.0, 10.0])
    b = pd.Series([7.0, 3.0])
    assert ind.taker_buy_ratio(v, b, 2).iloc[1] == pytest.approx(0.5)
    assert ind.volume_delta(v, b).tolist() == [4.0, -4.0]
    assert np.isnan(ind.taker_buy_ratio(pd.Series([0.0]), pd.Series([0.0]), 1).iloc[0])


def test_invalid_parameters() -> None:
    s = pd.Series([1.0, 2.0])
    with pytest.raises(ind.IndicatorError):
        ind.ema(s, 0)
    with pytest.raises(ind.IndicatorError):
        ind.macd(s, 26, 12)
    with pytest.raises(ind.IndicatorError):
        ind.ema(pd.Series([1.0, np.nan, 3.0]), 1)


# ----------------------------------------------------------------- causality


@pytest.mark.parametrize("cut", [300, 1234, 2999])
def test_every_indicator_is_truncation_invariant(bars: pd.DataFrame, cut: int) -> None:
    def compute(df: pd.DataFrame) -> pd.DataFrame:
        o, h, lo, c, v = df["open_time_ms"], df["high"], df["low"], df["close"], df["volume"]
        tb = df["taker_buy_base_volume"]
        parts = {
            "ema": ind.ema(c, 50),
            "rsi": ind.rsi(c, 14),
            "atr": ind.atr(h, lo, c, 14),
            "vwap": ind.session_vwap(o, h, lo, c, v),
            "relvol": ind.relative_volume(v, 20),
            "rv": ind.realized_volatility(c, 96),
            "pct": ind.rolling_percentile(ind.atr(h, lo, c, 14), 500, 100),
            "tbr": ind.taker_buy_ratio(v, tb, 4),
            "bo": ind.breakout_up(h, c, 20).astype(float),
        }
        frame = pd.DataFrame(parts)
        return (
            frame.join(ind.macd(c))
            .join(ind.adx(h, lo, c))
            .join(ind.bollinger(c))
            .join(ind.pivot_structure(h, lo, 2))
        )

    full = compute(bars)
    part = compute(bars.iloc[:cut].reset_index(drop=True))
    pd.testing.assert_frame_equal(full.iloc[:cut].reset_index(drop=True), part, rtol=1e-10)


def test_shuffling_the_future_changes_nothing(bars: pd.DataFrame) -> None:
    cut = 1500
    rng = np.random.default_rng(0)
    future = bars.iloc[cut:].sample(frac=1.0, random_state=rng).to_numpy()
    shuffled = bars.copy()
    shuffled.iloc[cut:] = future
    a = ind.adx(bars["high"], bars["low"], bars["close"]).iloc[:cut]
    b = ind.adx(shuffled["high"], shuffled["low"], shuffled["close"]).iloc[:cut]
    pd.testing.assert_frame_equal(a, b)
