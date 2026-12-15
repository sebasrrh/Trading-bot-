"""Pure, causal technical indicators.

Every function takes pandas Series/arrays in chronological order and returns values
where the output at row ``i`` depends only on rows ``<= i`` (verified by truncation
tests). Warm-up rows are NaN, never back-filled.

Conventions follow TA-Lib (which the test suite uses as an independent reference):

* EMA is seeded with the simple mean of the first ``n`` values.
* RSI, ATR and ADX use Wilder smoothing (alpha = 1/n) seeded with simple means.
* Bollinger bands use the population standard deviation (ddof=0).

The functions assume consecutive bars. Exchange-confirmed gaps are rare and are
flagged separately (``gap_flags``) so that callers can refuse to act on windows that
span one, instead of silently interpolating.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cryptoquant.core.errors import CryptoQuantError

DAY_MS = 86_400_000


class IndicatorError(CryptoQuantError):
    """Invalid indicator input or parameter."""


def _check_period(n: int) -> None:
    if n < 1:
        raise IndicatorError(f"period must be >= 1, got {n}")


def _seeded_recursive(values: np.ndarray, n: int, alpha: float, seed_start: int) -> np.ndarray:
    """y[k] = alpha*x[k] + (1-alpha)*y[k-1], seeded at ``seed_start+n-1`` with an SMA.

    Values before ``seed_start`` are ignored (they are warm-up NaNs from an upstream
    computation). Returns NaN until the seed row.
    """
    out = np.full(len(values), np.nan)
    first = seed_start + n - 1
    if first >= len(values):
        return out
    seed = float(np.mean(values[seed_start : first + 1]))
    tail = values[first:].copy()
    tail[0] = seed
    smoothed = pd.Series(tail).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    out[first:] = smoothed
    return out


def _first_valid(values: np.ndarray) -> int:
    idx = np.flatnonzero(~np.isnan(values))
    return int(idx[0]) if len(idx) else len(values)


def ema(series: pd.Series, n: int) -> pd.Series:
    _check_period(n)
    x = series.to_numpy(dtype=float)
    start = _first_valid(x)
    if np.isnan(x[start:]).any():
        raise IndicatorError("ema input contains NaN after warm-up")
    return pd.Series(_seeded_recursive(x, n, 2.0 / (n + 1), start), index=series.index)


def wilder(series: pd.Series, n: int) -> pd.Series:
    """Wilder's moving average (alpha=1/n) seeded with an SMA."""
    _check_period(n)
    x = series.to_numpy(dtype=float)
    start = _first_valid(x)
    return pd.Series(_seeded_recursive(x, n, 1.0 / n, start), index=series.index)


def sma(series: pd.Series, n: int) -> pd.Series:
    _check_period(n)
    return series.rolling(n, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder RSI (TA-Lib convention: first value at row ``n``)."""
    _check_period(n)
    diff = close.diff()
    gain = diff.clip(lower=0.0)
    loss = (-diff).clip(lower=0.0)
    avg_gain = wilder(gain, n)
    avg_loss = wilder(loss, n)
    total = avg_gain + avg_loss
    out = 100.0 * avg_gain / total
    # Flat window: no gains and no losses -> neutral 50 (TA-Lib returns 0; 50 avoids a
    # fake "oversold" reading on a frozen market).
    return out.where(total > 0, np.where(avg_gain.isna(), np.nan, 50.0))


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD line, signal line and histogram (TA-Lib alignment)."""
    if fast >= slow:
        raise IndicatorError("fast period must be shorter than slow period")
    # TA-Lib starts both EMAs at the same row (slow-1) so the fast EMA is seeded on the
    # last `fast` values of the first slow window.
    x = close.to_numpy(dtype=float)
    fast_seed_start = slow - fast
    fast_ema = _seeded_recursive(x, fast, 2.0 / (fast + 1), fast_seed_start)
    slow_ema = _seeded_recursive(x, slow, 2.0 / (slow + 1), 0)
    line = pd.Series(fast_ema - slow_ema, index=close.index)
    sig = ema(line, signal)
    line = line.where(sig.notna())
    return pd.DataFrame({"macd": line, "macd_signal": sig, "macd_hist": line - sig})


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(
        axis=1, skipna=False
    )
    tr.iloc[:1] = np.nan  # TA-Lib: first TR needs a previous close
    return tr


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    return wilder(true_range(high, low, close), n)


def adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.DataFrame:
    """ADX with +DI/-DI (Wilder, TA-Lib alignment: ADX first valid at row 2n-1)."""
    _check_period(n)
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    plus_dm.iloc[0] = np.nan
    minus_dm.iloc[0] = np.nan
    tr = true_range(high, low, close)
    # Wilder sums (not averages) seeded with the sum of the first n-1 values: the
    # ratio DM/TR is identical to the averaged form, so averages are used here.
    s_tr = _wilder_sum(tr, n)
    s_plus = _wilder_sum(plus_dm, n)
    s_minus = _wilder_sum(minus_dm, n)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * s_plus / s_tr
        minus_di = 100.0 * s_minus / s_tr
        di_sum = plus_di + minus_di
        dx = (100.0 * (plus_di - minus_di).abs() / di_sum).where(di_sum > 0, 0.0)
    dx = dx.where(plus_di.notna())
    return pd.DataFrame({"adx": wilder(dx, n), "plus_di": plus_di, "minus_di": minus_di})


def _wilder_sum(series: pd.Series, n: int) -> pd.Series:
    """TA-Lib's DM/TR accumulation: seed = sum of first n-1 values, then
    s[k] = s[k-1] - s[k-1]/n + x[k]; first output at row n (one value after seeding)."""
    x = series.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    start = _first_valid(x)
    seed_end = start + n - 1  # exclusive
    if seed_end >= len(x):
        return pd.Series(out, index=series.index)
    acc = float(np.sum(x[start:seed_end]))
    for k in range(seed_end, len(x)):
        acc = acc - acc / n + x[k]
        out[k] = acc
    return pd.Series(out, index=series.index)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.DataFrame:
    mid = sma(close, n)
    sd = close.rolling(n, min_periods=n).std(ddof=0)
    upper = mid + k * sd
    lower = mid - k * sd
    width = (upper - lower) / mid
    pct_b = (close - lower) / (upper - lower)
    return pd.DataFrame(
        {"bb_mid": mid, "bb_upper": upper, "bb_lower": lower, "bb_width": width, "bb_pct_b": pct_b}
    )


def session_vwap(
    open_time_ms: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    *,
    session_ms: int = DAY_MS,
) -> pd.Series:
    """VWAP anchored at each UTC session start (default: UTC midnight).

    Uses the typical price (h+l+c)/3. Bar ``i`` includes its own volume, so the value is
    known at the bar's close, which is when decisions on that bar are taken.
    """
    session = open_time_ms // session_ms
    pv = (high + low + close) / 3.0 * volume
    cum_pv = pv.groupby(session.to_numpy()).cumsum()
    cum_v = volume.groupby(session.to_numpy()).cumsum()
    vwap = cum_pv / cum_v
    # Zero-volume session start: fall back to the typical price.
    return vwap.where(cum_v > 0, (high + low + close) / 3.0)


def relative_volume(volume: pd.Series, n: int = 20) -> pd.Series:
    """Current volume / mean volume of the previous ``n`` bars (current bar excluded)."""
    base = volume.shift(1).rolling(n, min_periods=n).mean()
    return volume / base.where(base > 0)


def log_returns(close: pd.Series) -> pd.Series:
    return pd.Series(np.log(close.to_numpy(dtype=float)), index=close.index).diff()


def realized_volatility(close: pd.Series, n: int) -> pd.Series:
    """Rolling standard deviation of log returns (per bar, not annualised)."""
    return log_returns(close).rolling(n, min_periods=n).std(ddof=1)


def rolling_percentile(series: pd.Series, n: int, min_periods: int | None = None) -> pd.Series:
    """Fraction of the trailing ``n`` values (current included) that are <= current."""
    mp = n if min_periods is None else min_periods
    return series.rolling(n, min_periods=mp).rank(pct=True)


def taker_buy_ratio(volume: pd.Series, taker_buy_volume: pd.Series, n: int = 1) -> pd.Series:
    """Share of traded volume initiated by aggressive buyers over the last ``n`` bars."""
    vol = volume.rolling(n, min_periods=n).sum()
    buy = taker_buy_volume.rolling(n, min_periods=n).sum()
    return buy / vol.where(vol > 0)


def volume_delta(volume: pd.Series, taker_buy_volume: pd.Series) -> pd.Series:
    """Taker buy minus taker sell volume per bar (base units)."""
    return 2.0 * taker_buy_volume - volume


def breakout_up(high: pd.Series, close: pd.Series, n: int) -> pd.Series:
    """Close above the highest high of the previous ``n`` bars (current excluded)."""
    prior_high = high.shift(1).rolling(n, min_periods=n).max()
    return (close > prior_high).where(prior_high.notna())


def breakout_down(low: pd.Series, close: pd.Series, n: int) -> pd.Series:
    prior_low = low.shift(1).rolling(n, min_periods=n).min()
    return (close < prior_low).where(prior_low.notna())


def pivot_structure(high: pd.Series, low: pd.Series, k: int = 2) -> pd.DataFrame:
    """Swing-pivot market structure, causal.

    A pivot high at bar ``j`` (high strictly above the ``k`` bars on each side) is only
    confirmed at bar ``j+k``; it is recorded at that row. ``structure`` is +1 when the
    last two confirmed pivot highs AND lows are both higher (HH/HL), -1 when both are
    lower (LH/LL), else 0. NaN until two pivots of each kind exist.
    """
    _check_period(k)
    h = high.to_numpy(dtype=float)
    lo = low.to_numpy(dtype=float)
    n = len(h)
    structure = np.full(n, np.nan)
    last_ph = np.full(n, np.nan)
    last_pl = np.full(n, np.nan)
    highs: list[float] = []
    lows: list[float] = []
    for i in range(n):
        j = i - k
        if j - k >= 0:
            win_h = h[j - k : i + 1]
            if h[j] == win_h.max() and (win_h == h[j]).sum() == 1:
                highs.append(h[j])
            win_l = lo[j - k : i + 1]
            if lo[j] == win_l.min() and (win_l == lo[j]).sum() == 1:
                lows.append(lo[j])
        if highs:
            last_ph[i] = highs[-1]
        if lows:
            last_pl[i] = lows[-1]
        if len(highs) >= 2 and len(lows) >= 2:
            hh = highs[-1] > highs[-2]
            hl = lows[-1] > lows[-2]
            lh = highs[-1] < highs[-2]
            ll = lows[-1] < lows[-2]
            structure[i] = 1.0 if (hh and hl) else (-1.0 if (lh and ll) else 0.0)
    return pd.DataFrame(
        {"structure": structure, "last_pivot_high": last_ph, "last_pivot_low": last_pl},
        index=high.index,
    )


def gap_flags(open_time_ms: pd.Series, tf_ms: int, lookback: int) -> pd.DataFrame:
    """``gap_before``: bar follows missing bars; ``gap_in_window``: a gap occurred within
    the last ``lookback`` bars (current included)."""
    step = open_time_ms.diff()
    gap_before = (step > tf_ms).fillna(False)
    in_window = gap_before.astype(int).rolling(lookback, min_periods=1).max().astype(bool)
    return pd.DataFrame({"gap_before": gap_before, "gap_in_window": in_window})
