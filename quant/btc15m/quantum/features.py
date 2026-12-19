"""Research dataset: one row per 15-minute boundary, from 1-minute candles.

Decision time t is a 15-minute boundary (the Kalshi window opens there).
P_t is the close of the minute [t-1m, t). The label uses P_{t+15} = the
close of the minute [t+14m, t+15m):

    R_{t,15} = ln(P_{t+15} / P_t)
    y = UP (1) if R > tau, DOWN (0) if R < -tau, NEUTRAL (2) otherwise,
    tau = cost_bps + min_edge_bps (in log-return units).

Rows are 15 minutes apart, so labels do not overlap; the evaluation still
leaves an embargo of one row between training and test data.

Features use only minutes that closed by t (rolling windows end at t-1m):
  r_1, r_5, r_15, r_60      log returns over the last 1, 5, 15, 60 minutes
  rv_15, rv_60              realized volatility sqrt(sum r_1^2)
  ema_dev_10, ema_dev_30    (P - EMA_n) / EMA_n, alpha = 2 / (n + 1)
  vwap_dev_60               (P - VWAP_60) / VWAP_60
  nvd_15                    sum(sign(close - open) v) / (sum v + eps): a candle
                            proxy for volume delta (candles carry no aggressor side)
  vol_z_60                  log volume of the last 15 min vs its past-day mean, in sd
  range_15                  (max high - min low) / P over the last 15 minutes
  hour_sin, hour_cos        time of day (UTC)

Not available from candles, so not used (no stand-ins are fabricated):
order-book depth and imbalance, true aggressor volume, funding, open
interest, liquidations, cross-exchange basis. The live bot records some of
these (spot order book, composite venues); a later dataset can add them.
"""

from __future__ import annotations

import hashlib
from typing import Dict

import numpy as np
import pandas as pd

NS_MIN = 60_000_000_000
WIN = 15

FEATURES = ("r_1", "r_5", "r_15", "r_60", "rv_15", "rv_60", "ema_dev_10", "ema_dev_30", "vwap_dev_60",
            "nvd_15", "vol_z_60", "range_15", "hour_sin", "hour_cos")


def minute_frame(bars: Dict[int, tuple]) -> pd.DataFrame:
    """Dense minute frame (missing minutes carry the close, zero volume)."""
    from ..ta_strategy import bars_frame

    return bars_frame(bars, min(bars), max(bars) + NS_MIN)


def build(bars: Dict[int, tuple], cost_bps: float = 10.0, min_edge_bps: float = 0.0,
          include_open: bool = False) -> pd.DataFrame:
    """``include_open`` keeps boundaries whose window has not closed yet
    (R = NaN, y = y_up = -1): the forward paper predictor needs the newest
    row before its outcome exists. Research datasets leave it off."""
    df = minute_frame(bars)
    c, o, h, lo, v = (df[k].to_numpy(float) for k in ("c", "o", "h", "l", "v"))
    idx = df.index.to_numpy()
    r1 = np.diff(np.log(c), prepend=np.nan)
    s = pd.Series
    ema10 = s(c).ewm(span=10, adjust=False).mean().to_numpy()
    ema30 = s(c).ewm(span=30, adjust=False).mean().to_numpy()
    pv = s(c * v).rolling(60).sum().to_numpy()
    vv = s(v).rolling(60).sum().to_numpy()
    sgn = np.sign(c - o)
    nvd = s(sgn * v).rolling(15).sum().to_numpy() / (s(v).rolling(15).sum().to_numpy() + 1e-12)
    lv15 = np.log(s(v).rolling(15).sum().to_numpy() + 1e-9)
    lv_mu = s(lv15).rolling(1440, min_periods=240).mean().shift(15).to_numpy()
    lv_sd = s(lv15).rolling(1440, min_periods=240).std().shift(15).to_numpy()
    hh = s(h).rolling(15).max().to_numpy()
    ll = s(lo).rolling(15).min().to_numpy()
    rv15 = np.sqrt(s(r1 ** 2).rolling(15).sum().to_numpy())
    rv60 = np.sqrt(s(r1 ** 2).rolling(60).sum().to_numpy())
    lc = np.log(c)

    def lag_ret(k):
        out = np.full_like(lc, np.nan)
        out[k:] = lc[k:] - lc[:-k]
        return out

    feats = {
        "r_1": lag_ret(1), "r_5": lag_ret(5), "r_15": lag_ret(15), "r_60": lag_ret(60),
        "rv_15": rv15, "rv_60": rv60,
        "ema_dev_10": (c - ema10) / ema10, "ema_dev_30": (c - ema30) / ema30,
        "vwap_dev_60": c / (pv / np.maximum(vv, 1e-12)) - 1.0,
        "nvd_15": nvd, "vol_z_60": (lv15 - lv_mu) / lv_sd, "range_15": (hh - ll) / c,
    }
    # row i of the minute frame is the minute [idx_i, idx_i + 1m); at boundary t the
    # last closed minute is t - 1m, so features come from row pos(t - 1m)
    pos = {int(t): i for i, t in enumerate(idx)}
    first = int(idx[0]) - int(idx[0]) % (WIN * NS_MIN) + WIN * NS_MIN
    rows = []
    tau = (cost_bps + min_edge_bps) * 1e-4
    last = int(idx[-1]) + NS_MIN + 1 if include_open else int(idx[-1]) - WIN * NS_MIN + 1
    for t in range(first, last, WIN * NS_MIN):
        i, j = pos.get(t - NS_MIN), pos.get(t + (WIN - 1) * NS_MIN)
        if i is None or i < 1500 or (j is None and not include_open):  # a day of history for the volume statistics
            continue
        hr = ((t // NS_MIN) % 1440) / 60.0
        row = {k: float(f[i]) for k, f in feats.items()}
        row.update(hour_sin=np.sin(2 * np.pi * hr / 24), hour_cos=np.cos(2 * np.pi * hr / 24), ts=t, P=float(c[i]))
        if j is None:
            row.update(R=float("nan"), y=-1, y_up=-1)
        else:
            R = lc[j] - lc[i]
            row.update(R=float(R), y=int(1 if R > tau else 0 if R < -tau else 2), y_up=int(R > 0))
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.dropna(subset=list(FEATURES)).reset_index(drop=True)


def fingerprint(df: pd.DataFrame) -> str:
    """Hash of the dataset (timestamps, prices, labels, features)."""
    h = hashlib.sha256()
    h.update(df[["ts", "P", "R", "y"] + list(FEATURES)].to_numpy(float).tobytes())
    return h.hexdigest()[:16]


class Standardizer:
    """Mean / sd fitted on training rows only (no look-ahead), clipped to +-5 sd."""

    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mu, self.sd = x.mean(axis=0), x.std(axis=0) + 1e-12
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mu) / self.sd, -5, 5)


class PCA:
    """Top-k principal axes and their scales, fitted on training rows only
    (maps the feature vector onto the qubit budget)."""

    def __init__(self, k: int) -> None:
        self.k = k

    def fit(self, x: np.ndarray) -> "PCA":
        self.mu = x.mean(axis=0)
        _, _, vt = np.linalg.svd(x - self.mu, full_matrices=False)
        self.axes = vt[: self.k]
        self.sd = ((x - self.mu) @ self.axes.T).std(axis=0) + 1e-12
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.clip(((x - self.mu) @ self.axes.T) / self.sd, -5, 5)
