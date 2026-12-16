"""Incremental, zero-lookahead microstructure / volatility estimators and the
analytic digital fair value.

Design rules (these are what make training-serving parity exact):

1. **All mutation is event-driven.** Estimators change state only when an event
   is fed to them. Queries (``value(now)``, ``stats()``...) are pure functions of
   the state, so a feature computed at time t depends only on events with
   ``ts < t`` and never on *when* or *how often* the state was queried. Live
   scoring every 1 s and research snapshots every 5 s therefore see identical
   feature values at common timestamps.
2. **No subtract-to-expire running sums.** Rolling windows are stored in bounded
   ring buffers / time buckets and summed at query time; exponential estimators
   use multiplicative decay. Memory is O(1) in run time and results do not depend
   on floating-point drift histories.
3. Every estimator is O(1) or O(window) per event with a hard memory bound.

No retail indicators live here: everything is an estimator of a quantity from
market-microstructure theory (Kyle 1985; Easley, Lopez de Prado & O'Hara 2012;
Hawkes 1971; Cont, Kukanov & Stoikov 2014; Stoikov 2018; Barndorff-Nielsen &
Shephard 2004; Andersen, Dobrev & Schaumburg 2012; Corsi 2009; Amihud 2002).
"""

from __future__ import annotations

import bisect
import math
from collections import deque
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr

LN2 = math.log(2.0)
INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
NAN = float("nan")

# Jump-robust variance scaling constants.
BPV_SCALE = math.pi / 2.0  # mu_1^{-2}, mu_1 = E|Z| = sqrt(2/pi)
MEDRV_SCALE = math.pi / (6.0 - 4.0 * math.sqrt(3.0) + math.pi)


def decay(dt_s: float, half_life_s: float) -> float:
    """Multiplicative weight decay for an elapsed time ``dt_s``."""
    if dt_s <= 0.0:
        return 1.0
    return math.exp(-LN2 * dt_s / half_life_s)


# --------------------------------------------------------------------------
# Generic bounded containers
# --------------------------------------------------------------------------


class NumpyRing:
    """Fixed-capacity float ring buffer. ``last(k)`` returns oldest->newest."""

    __slots__ = ("cap", "buf", "pos", "count")

    def __init__(self, cap: int) -> None:
        self.cap = int(cap)
        self.buf = np.zeros(self.cap, dtype=np.float64)
        self.pos = 0
        self.count = 0

    def push(self, x: float) -> None:
        self.buf[self.pos] = x
        self.pos = (self.pos + 1) % self.cap
        if self.count < self.cap:
            self.count += 1

    def push_zeros(self, m: int) -> None:
        for _ in range(min(int(m), self.cap)):
            self.push(0.0)

    def last(self, k: int) -> np.ndarray:
        k = min(int(k), self.count)
        if k <= 0:
            return self.buf[:0]
        start = self.pos - k
        if start >= 0:
            return self.buf[start : self.pos]
        return np.concatenate((self.buf[start:], self.buf[: self.pos]))

    def clear(self) -> None:
        self.buf[:] = 0.0
        self.pos = 0
        self.count = 0


class TimeBuckets:
    """Rolling clock-time sums of ``n_series`` series using fixed-width buckets.

    ``add`` (event-driven) advances the bucket cursor and accumulates; ``window``
    is a pure query that ignores buckets older than the window *relative to the
    query time*, so stale buckets never leak into a late query.
    """

    __slots__ = ("bucket_ns", "cap", "n", "buf", "cur")

    def __init__(self, bucket_s: float, max_window_s: float, n_series: int) -> None:
        self.bucket_ns = int(round(bucket_s * 1e9))
        self.cap = int(math.ceil(max_window_s / bucket_s)) + 1
        self.n = n_series
        self.buf = np.zeros((self.cap, n_series), dtype=np.float64)
        self.cur: Optional[int] = None

    def _advance(self, b: int) -> None:
        if self.cur is None:
            self.cur = b
            return
        if b <= self.cur:
            return
        steps = b - self.cur
        if steps >= self.cap:
            self.buf[:] = 0.0
        else:
            idx = np.arange(self.cur + 1, b + 1) % self.cap
            self.buf[idx] = 0.0
        self.cur = b

    def add(self, ts_ns: int, values: Sequence[float]) -> None:
        b = ts_ns // self.bucket_ns
        self._advance(b)
        row = self.buf[self.cur % self.cap]  # type: ignore[operator]
        for i, v in enumerate(values):
            row[i] += v

    def window(self, now_ns: int, window_s: float) -> np.ndarray:
        """Sums over buckets in (now - window, now]; pure."""
        if self.cur is None:
            return np.zeros(self.n)
        k = max(1, int(round(window_s * 1e9 / self.bucket_ns)))
        k = min(k, self.cap - 1)
        b_now = now_ns // self.bucket_ns
        lo = b_now - k + 1
        hi = min(self.cur, b_now)
        if hi < lo:
            return np.zeros(self.n)
        idx = np.arange(lo, hi + 1) % self.cap
        return self.buf[idx].sum(axis=0)


class EWMeanVar:
    """Exponentially weighted mean/variance (weighted Welford)."""

    __slots__ = ("sw", "mean", "m2", "n")

    def __init__(self) -> None:
        self.sw = 0.0
        self.mean = 0.0
        self.m2 = 0.0
        self.n = 0

    def update(self, x: float, dec: float) -> None:
        self.sw = self.sw * dec + 1.0
        d = x - self.mean
        self.mean += d / self.sw
        self.m2 = self.m2 * dec + d * (x - self.mean)
        self.n += 1

    @property
    def var(self) -> float:
        return self.m2 / self.sw if self.sw > 0 else NAN

    def zscore(self, x: float) -> float:
        v = self.var
        if not (v > 0):
            return NAN
        return (x - self.mean) / math.sqrt(v)


class EWRegression:
    """Exponentially weighted univariate OLS ``y = a + b x`` with slope t-stat."""

    __slots__ = ("sw", "sw2", "mx", "my", "sxx", "syy", "sxy", "n")

    def __init__(self) -> None:
        self.sw = self.sw2 = 0.0
        self.mx = self.my = 0.0
        self.sxx = self.syy = self.sxy = 0.0
        self.n = 0

    def update(self, x: float, y: float, dec: float) -> None:
        self.sw = self.sw * dec + 1.0
        self.sw2 = self.sw2 * dec * dec + 1.0
        dx = x - self.mx
        dy = y - self.my
        self.mx += dx / self.sw
        self.my += dy / self.sw
        self.sxx = self.sxx * dec + dx * (x - self.mx)
        self.syy = self.syy * dec + dy * (y - self.my)
        self.sxy = self.sxy * dec + dx * (y - self.my)
        self.n += 1

    def slope(self) -> float:
        return self.sxy / self.sxx if self.sxx > 1e-300 else NAN

    def r2(self) -> float:
        den = self.sxx * self.syy
        return (self.sxy * self.sxy) / den if den > 1e-300 else NAN

    def tstat(self) -> float:
        b = self.slope()
        if not math.isfinite(b) or self.sw2 <= 0:
            return NAN
        neff = self.sw * self.sw / self.sw2
        if neff <= 3:
            return NAN
        ssr = max(self.syy - b * self.sxy, 0.0)
        se2 = ssr / (self.sxx * (neff - 2.0))
        return b / math.sqrt(se2) if se2 > 0 else NAN


# --------------------------------------------------------------------------
# Realised variance family (RV, Bipower, MedRV) on a previous-tick grid
# --------------------------------------------------------------------------


class GridSampler:
    """Previous-tick sampling of a log-price on a fixed clock grid.

    ``update(ts, logp)`` returns the log-returns of every grid interval that
    closed strictly before ``ts`` (the price at a boundary is the last price
    observed before it), followed by zeros for empty intervals.
    """

    __slots__ = ("step_ns", "g", "p_open", "p_last", "max_fill")

    def __init__(self, step_s: float, max_fill: int) -> None:
        self.step_ns = int(round(step_s * 1e9))
        self.g: Optional[int] = None
        self.p_open = NAN
        self.p_last = NAN
        self.max_fill = int(max_fill)

    def update(self, ts_ns: int, logp: float) -> Tuple[Optional[float], int]:
        """Returns ``(closed_return or None, n_empty_intervals)``."""
        g = ts_ns // self.step_ns
        if self.g is None:
            self.g, self.p_open, self.p_last = g, logp, logp
            return None, 0
        if g > self.g:
            r = self.p_last - self.p_open
            n_empty = min(g - self.g - 1, self.max_fill)
            self.g = g
            self.p_open = self.p_last
            self.p_last = logp
            return r, n_empty
        self.p_last = logp
        return None, 0


class RealizedVariance:
    """Multi-horizon RV, Bipower Variation and MedRV of grid returns.

    All outputs are *variance rates per second* so they compose directly with a
    horizon in seconds:  E[Var(ln S_T/S_t)] ~= rate * tau.

    * RV     = sum r_i^2                       (consistent for QV = IV + jumps)
    * BPV    = (pi/2) * sum |r_i||r_{i-1}|     (consistent for IV only)
    * MedRV  = c * sum med(|r_{i-1}|,|r_i|,|r_{i+1}|)^2   (jump-robust, ADS 2012)
    * Jump   = max(RV - BPV, 0)
    """

    def __init__(self, sample_s: float, windows_s: Sequence[float]) -> None:
        self.sample_s = float(sample_s)
        self.windows_s = tuple(float(w) for w in windows_s)
        self.ks = [max(3, int(round(w / sample_s))) for w in self.windows_s]
        cap = max(self.ks)
        self.r = NumpyRing(cap)
        self.bp = NumpyRing(cap)
        self.med = NumpyRing(cap)
        self._a1: Optional[float] = None  # |r_{i-1}|
        self._a2: Optional[float] = None  # |r_{i-2}|
        self.n_total = 0

    def push(self, r: float) -> None:
        a = abs(r)
        a1, a2 = self._a1, self._a2
        self.r.push(r)
        self.bp.push(a * a1 if a1 is not None else NAN)
        if a1 is not None and a2 is not None:
            m = sorted((a2, a1, a))[1]
            self.med.push(m * m)
        else:
            self.med.push(NAN)
        self._a2, self._a1 = a1, a
        self.n_total += 1

    def push_zeros(self, m: int) -> None:
        for _ in range(min(int(m), self.r.cap)):
            self.push(0.0)

    def stats(self, j: int) -> Tuple[float, float, float, int]:
        """(rv_rate, bpv_rate, medrv_rate, n) for window j; pure."""
        k = self.ks[j]
        r = self.r.last(k)
        n = len(r)
        if n < 3:
            return NAN, NAN, NAN, n
        rv = float(np.dot(r, r)) / (n * self.sample_s)
        bp = self.bp.last(k)
        bp = bp[np.isfinite(bp)]
        bpv = BPV_SCALE * float(bp.mean()) / self.sample_s if len(bp) else NAN
        md = self.med.last(k)
        md = md[np.isfinite(md)]
        medrv = MEDRV_SCALE * float(md.mean()) / self.sample_s if len(md) else NAN
        return rv, bpv, medrv, n

    def realized_skew(self, j: int) -> float:
        """sqrt(n) * sum r^3 / (sum r^2)^{3/2} of the per-sample returns."""
        r = self.r.last(self.ks[j])
        n = len(r)
        if n < 20:
            return NAN
        s2 = float(np.dot(r, r))
        if s2 <= 0:
            return 0.0
        return math.sqrt(n) * float(np.sum(r * r * r)) / s2**1.5


# --------------------------------------------------------------------------
# Price impact: Kyle's lambda
# --------------------------------------------------------------------------


class KyleLambda:
    """EW regression of bar mid-returns (bps) on bar signed notional ($M).

    ``dP_bar = lambda * Q_bar + e``. Estimating at two bar sizes separates
    permanent from transitory impact: with purely permanent impact the slope is
    scale-invariant, with transitory (reverting) impact the long-bar slope
    shrinks, so ``lambda_long / lambda_short`` estimates the permanent share.
    """

    __slots__ = ("bar_ns", "reg", "dec", "b", "q", "start_lp", "last_lp", "max_fill")

    def __init__(self, bar_s: float, half_life_bars: float, max_fill: int = 10) -> None:
        self.bar_ns = int(round(bar_s * 1e9))
        self.reg = EWRegression()
        self.dec = decay(1.0, half_life_bars)
        self.b: Optional[int] = None
        self.q = 0.0
        self.start_lp = NAN
        self.last_lp = NAN
        self.max_fill = max_fill

    def _roll(self, ts_ns: int) -> None:
        b = ts_ns // self.bar_ns
        if self.b is None:
            self.b = b
            self.start_lp = self.last_lp
            return
        if b > self.b:
            if math.isfinite(self.start_lp) and math.isfinite(self.last_lp):
                y = (self.last_lp - self.start_lp) * 1e4
                self.reg.update(self.q, y, self.dec)
                for _ in range(min(b - self.b - 1, self.max_fill)):
                    self.reg.update(0.0, 0.0, self.dec)
            self.b = b
            self.q = 0.0
            self.start_lp = self.last_lp

    def on_trade(self, ts_ns: int, signed_notional_musd: float) -> None:
        self._roll(ts_ns)
        self.q += signed_notional_musd

    def on_mid(self, ts_ns: int, logmid: float) -> None:
        self._roll(ts_ns)
        self.last_lp = logmid
        if not math.isfinite(self.start_lp):
            self.start_lp = logmid


# --------------------------------------------------------------------------
# Order-flow toxicity: VPIN
# --------------------------------------------------------------------------


class VPIN:
    """Volume-synchronised probability of informed trading (ELO 2012).

    Trades fill equal-volume buckets of size ``V``; each completed bucket
    contributes ``|V_buy - V_sell| / V``. VPIN is the mean over the last ``n``
    buckets. Also exposes the volume-clock speed (time to fill a bucket relative
    to its own recent average: < 1 means volume is arriving faster than usual)
    and the empirical CDF rank of the current VPIN (ELO's toxicity alarm).
    """

    def __init__(self, bucket_volume: float, n_buckets: int = 50, rank_window: int = 500) -> None:
        self.V = float(bucket_volume)
        self.n = int(n_buckets)
        self.imb = NumpyRing(n_buckets)
        self.dur = NumpyRing(n_buckets)
        self.buy = 0.0
        self.sell = 0.0
        self.start_ts: Optional[int] = None
        self._hist: deque = deque(maxlen=rank_window)
        self._sorted: list = []
        self.n_done = 0

    def on_trade(self, ts_ns: int, qty: float, sign: int) -> None:
        if self.start_ts is None:
            self.start_ts = ts_ns
        remaining = qty
        guard = 0
        while remaining > 1e-15 and guard < 1000:
            guard += 1
            room = self.V - (self.buy + self.sell)
            take = remaining if remaining < room else room
            if sign > 0:
                self.buy += take
            else:
                self.sell += take
            remaining -= take
            if self.buy + self.sell >= self.V * (1.0 - 1e-12):
                self._close(ts_ns)

    def _close(self, ts_ns: int) -> None:
        self.imb.push(abs(self.buy - self.sell) / self.V)
        self.dur.push((ts_ns - (self.start_ts or ts_ns)) / 1e9)
        self.buy = self.sell = 0.0
        self.start_ts = ts_ns
        self.n_done += 1
        if self.imb.count >= min(self.n, 10):
            v = self.vpin()
            if len(self._hist) == self._hist.maxlen:
                old = self._hist[0]
                del self._sorted[bisect.bisect_left(self._sorted, old)]
            self._hist.append(v)
            bisect.insort(self._sorted, v)

    def vpin(self) -> float:
        x = self.imb.last(self.n)
        return float(x.mean()) if len(x) >= min(self.n, 10) else NAN

    def rank(self) -> float:
        v = self.vpin()
        if not math.isfinite(v) or len(self._sorted) < 50:
            return NAN
        return bisect.bisect_right(self._sorted, v) / len(self._sorted)

    def clock_speed(self) -> float:
        d = self.dur.last(self.n)
        if len(d) < 10:
            return NAN
        m = float(d.mean())
        return float(d[-5:].mean()) / m if m > 0 else NAN


# --------------------------------------------------------------------------
# Arrival intensity / self-excitation
# --------------------------------------------------------------------------


class MultiScaleIntensity:
    """Exponential-kernel conditional intensities at several time scales.

    ``lambda_tau(t) = sum_i w_i exp(-(t - t_i)/tau) / tau`` is the self-exciting
    (Hawkes) sum statistic for kernel decay 1/tau; it estimates the arrival rate
    in events/s. Short/long ratios measure burstiness (clustering); pure query.
    """

    __slots__ = ("taus", "vals", "last")

    def __init__(self, taus_s: Sequence[float]) -> None:
        self.taus = tuple(float(t) for t in taus_s)
        self.vals = [0.0] * len(self.taus)
        self.last: Optional[int] = None

    def update(self, ts_ns: int, w: float = 1.0) -> None:
        if self.last is not None:
            dt = (ts_ns - self.last) / 1e9
            if dt > 0:
                for i, tau in enumerate(self.taus):
                    self.vals[i] *= math.exp(-dt / tau)
        for i, tau in enumerate(self.taus):
            self.vals[i] += w / tau
        if self.last is None or ts_ns > self.last:
            self.last = ts_ns

    def values(self, now_ns: int) -> list:
        if self.last is None:
            return [0.0] * len(self.taus)
        dt = max(0.0, (now_ns - self.last) / 1e9)
        return [v * math.exp(-dt / tau) for v, tau in zip(self.vals, self.taus)]


class CountBinner:
    """Event counts in fixed bins -> Fano factor -> Hawkes branching proxy.

    For a stationary Hawkes process the variance/mean ratio of counts in long
    bins tends to 1/(1-n)^2, n = branching ratio. ``n_hat = 1 - 1/sqrt(F)``
    is a moment estimator (downward biased for bins not >> kernel scale).
    """

    __slots__ = ("bin_ns", "ring", "b", "c")

    def __init__(self, bin_s: float, n_bins: int) -> None:
        self.bin_ns = int(round(bin_s * 1e9))
        self.ring = NumpyRing(n_bins)
        self.b: Optional[int] = None
        self.c = 0.0

    def on_event(self, ts_ns: int, w: float = 1.0) -> None:
        b = ts_ns // self.bin_ns
        if self.b is None:
            self.b = b
        elif b > self.b:
            self.ring.push(self.c)
            self.ring.push_zeros(b - self.b - 1)
            self.b = b
            self.c = 0.0
        self.c += w

    def branching(self) -> float:
        x = self.ring.last(self.ring.cap)
        if len(x) < 30:
            return NAN
        m = float(x.mean())
        if m <= 0:
            return NAN
        f = float(x.var()) / m
        if f <= 1.0:
            return 0.0
        return min(0.99, 1.0 - 1.0 / math.sqrt(f))


def fit_hawkes_exp(times_s: np.ndarray, horizon_s: float) -> Dict[str, float]:
    """MLE of a univariate Hawkes process with kernel ``alpha*beta*exp(-beta t)``.

    Intensity: lambda(t) = mu + alpha*beta * sum_{t_i<t} exp(-beta (t - t_i));
    alpha is the branching ratio. Research diagnostic (offline), O(n) per eval.
    """
    t = np.asarray(times_s, dtype=np.float64)
    t = t - t[0]
    T = float(horizon_s)
    n = len(t)
    if n < 50:
        return {"mu": NAN, "alpha": NAN, "beta": NAN, "loglik": NAN, "n": n}
    dts = np.diff(t)

    def nll(theta: np.ndarray) -> float:
        mu = math.exp(theta[0])
        alpha = 1.0 / (1.0 + math.exp(-theta[1])) * 0.99
        beta = math.exp(theta[2])
        e = np.exp(-beta * dts)
        r = np.empty(n)
        r[0] = 0.0
        acc = 0.0
        for i in range(1, n):  # R_i = e_i (1 + R_{i-1})
            acc = e[i - 1] * (1.0 + acc)
            r[i] = acc
        lam = mu + alpha * beta * r
        comp = mu * T + alpha * float(np.sum(1.0 - np.exp(-beta * (T - t))))
        return -(float(np.sum(np.log(lam))) - comp)

    x0 = np.array([math.log(n / T * 0.5), 0.0, math.log(1.0)])
    res = minimize(nll, x0, method="L-BFGS-B")
    mu = math.exp(res.x[0])
    alpha = 0.99 / (1.0 + math.exp(-res.x[1]))
    beta = math.exp(res.x[2])
    return {"mu": mu, "alpha": alpha, "beta": beta, "loglik": -float(res.fun), "n": n}


# --------------------------------------------------------------------------
# Order book: imbalance, micro-price, OFI
# --------------------------------------------------------------------------


def top_imbalance(bq: float, aq: float) -> float:
    """(q_b - q_a)/(q_b + q_a) in [-1, 1]."""
    s = bq + aq
    return (bq - aq) / s if s > 0 else NAN


def depth_imbalance(bid_qty: Sequence[float], ask_qty: Sequence[float], levels: int, half_life_levels: float = 0.0) -> float:
    """Multi-level imbalance; optional geometric level weights 2^{-i/hl}."""
    nb = min(levels, len(bid_qty))
    na = min(levels, len(ask_qty))
    if nb == 0 or na == 0:
        return NAN
    if half_life_levels > 0:
        sb = sum(q * 2.0 ** (-i / half_life_levels) for i, q in enumerate(bid_qty[:nb]))
        sa = sum(q * 2.0 ** (-i / half_life_levels) for i, q in enumerate(ask_qty[:na]))
    else:
        sb = sum(bid_qty[:nb])
        sa = sum(ask_qty[:na])
    return (sb - sa) / (sb + sa) if sb + sa > 0 else NAN


def weighted_microprice(bid: float, bq: float, ask: float, aq: float) -> float:
    """First-order Stoikov/Gatheral micro-price I*ask + (1-I)*bid, I = q_b/(q_b+q_a).

    I is (to first order) the probability that the next mid move is up, so this
    is the probability-weighted next mid. The full Stoikov G-function correction
    is fitted from data in ``models_calibration.StoikovMicroprice``.
    """
    s = bq + aq
    if s <= 0:
        return 0.5 * (bid + ask)
    return (bid * aq + ask * bq) / s


def ofi_increment(pb: float, qb: float, pa: float, qa: float, pb0: float, qb0: float, pa0: float, qa0: float) -> float:
    """Cont-Kukanov-Stoikov (2014) order-flow imbalance contribution e_n."""
    e = 0.0
    if pb >= pb0:
        e += qb
    if pb <= pb0:
        e -= qb0
    if pa <= pa0:
        e -= qa
    if pa >= pa0:
        e += qa0
    return e


class LeeReady:
    """Lee-Ready (1991) trade classification: quote rule, tick-rule tie-break."""

    __slots__ = ("last_px", "last_sign")

    def __init__(self) -> None:
        self.last_px = NAN
        self.last_sign = 1

    def classify(self, price: float, mid: float) -> int:
        if math.isfinite(mid) and price > mid:
            s = 1
        elif math.isfinite(mid) and price < mid:
            s = -1
        elif math.isfinite(self.last_px) and price > self.last_px:
            s = 1
        elif math.isfinite(self.last_px) and price < self.last_px:
            s = -1
        else:
            s = self.last_sign  # zero-tick: carry previous sign
        if price != self.last_px:
            self.last_px = price
        self.last_sign = s
        return s


class Amihud:
    """EW Amihud illiquidity: |bar log-return| (bps) per $1M traded, on clock bars."""

    __slots__ = ("bar_ns", "dec", "ew", "b", "p0", "p_last", "notional")

    def __init__(self, bar_s: float = 60.0, half_life_bars: float = 15.0) -> None:
        self.bar_ns = int(round(bar_s * 1e9))
        self.dec = decay(1.0, half_life_bars)
        self.ew = EWMeanVar()
        self.b: Optional[int] = None
        self.p0 = NAN
        self.p_last = NAN
        self.notional = 0.0

    def on_trade(self, ts_ns: int, price: float, notional_usd: float) -> None:
        b = ts_ns // self.bar_ns
        if self.b is None:
            self.b, self.p0 = b, price
        elif b > self.b:
            if self.notional > 0 and self.p0 > 0:
                illiq = abs(math.log(self.p_last / self.p0)) * 1e4 / (self.notional / 1e6)
                self.ew.update(illiq, self.dec)
            self.b, self.p0, self.notional = b, self.p_last, 0.0
        self.p_last = price
        self.notional += notional_usd

    def value(self) -> float:
        return self.ew.mean if self.ew.n > 0 else NAN


class EWVolumeWeighted:
    """Time-decayed, volume-weighted mean (e.g. effective spread in bps); pure query."""

    __slots__ = ("hl", "num", "den", "last")

    def __init__(self, half_life_s: float) -> None:
        self.hl = half_life_s
        self.num = 0.0
        self.den = 0.0
        self.last: Optional[int] = None

    def update(self, ts_ns: int, x: float, w: float) -> None:
        if self.last is not None:
            d = decay((ts_ns - self.last) / 1e9, self.hl)
            self.num *= d
            self.den *= d
        self.num += w * x
        self.den += w
        if self.last is None or ts_ns > self.last:
            self.last = ts_ns

    def value(self) -> float:
        return self.num / self.den if self.den > 0 else NAN


# --------------------------------------------------------------------------
# Analytic fair value of the 15-minute digital
# --------------------------------------------------------------------------


def norm_pdf(x):
    return INV_SQRT_2PI * np.exp(-0.5 * np.asarray(x) ** 2)


def digital_up_prob(
    logm,
    var_diff,
    mu_tau=0.0,
    skew_tau=0.0,
    smile_term=0.0,
    noise_var=0.0,
    clip: float = 1e-4,
):
    """P(S_T > K | F_t) for a drift- and skew-adjusted lognormal diffusion.

    Parameters (all broadcastable numpy arrays or floats)
    ----------
    logm      : ln(S_t / K)
    var_diff  : forecast diffusive variance of ln S over the remaining horizon,
                sigma_hat^2 * tau (HAR-RV forecast rate * seconds)
    mu_tau    : carry drift over the horizon (funding / cost of carry) * tau
    skew_tau  : skewness of ln(S_T/S_t) over the horizon (Gram-Charlier term)
    smile_term: phi(d1)*sqrt(tau)*d sigma/dk from an implied-vol smile
                (digital = Phi(d2) - vega * dsigma/dK)
    noise_var : settlement-noise variance (the settlement print lands on bid or
                ask: ~ (half-spread)^2), added to the terminal variance

    d2 = (ln(S/K) + mu*tau - var/2) / sqrt(var + eta^2)
    p  = Phi(d2) + phi(d2) * (gamma/6) * (d2^2 - 1)  -  smile_term
    """
    logm = np.asarray(logm, dtype=np.float64)
    var_diff = np.maximum(np.asarray(var_diff, dtype=np.float64), 1e-14)
    sd = np.sqrt(var_diff + noise_var)
    d2 = (logm + mu_tau - 0.5 * var_diff) / sd
    p = ndtr(d2) + norm_pdf(d2) * (np.asarray(skew_tau) / 6.0) * (d2 * d2 - 1.0) - smile_term
    return np.clip(p, clip, 1.0 - clip)


def standardized_moneyness(logm, var_total):
    """z_t = ln(S_t/K) / (sigma_hat * sqrt(tau))."""
    return np.asarray(logm) / np.sqrt(np.maximum(np.asarray(var_total), 1e-14))


def touch_prob(logm, var_total):
    """Reflection principle (Brownian bridge) probability of touching K before
    T under a driftless diffusion: 2 * Phi(-|ln(S/K)| / (sigma sqrt(tau)))."""
    return np.clip(2.0 * ndtr(-np.abs(logm) / np.sqrt(np.maximum(var_total, 1e-14))), 0.0, 1.0)


def smile_slope_from_rr25(rr25, atm_iv):
    """d sigma / d z from a 25-delta risk reversal, z = k / (sigma sqrt(tau_iv)).

    25-delta strikes sit at z ~ +/-0.674, so RR25 = sigma(+0.674) - sigma(-0.674)
    gives slope RR25 / 1.349 in standardised-moneyness units (sticky-z smile).
    """
    return np.asarray(rr25) / 1.349


def logit(p, eps: float = 1e-6):
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * (1.0 + np.tanh(0.5 * x))
