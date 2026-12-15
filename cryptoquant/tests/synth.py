"""Synthetic but internally consistent multi-timeframe candles for pipeline tests.

15m bars follow a regime-switching random walk (trending up, ranging, trending down,
plus volatility bursts) so that every regime and both strategies get exercised. 1h and
4h bars are exact resamples of the 15m bars, as on a real exchange.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cryptoquant.core.timeutils import Timeframe

START_MS = 1_704_067_200_000  # 2024-01-01T00:00:00Z


def synthetic_15m(n: int, seed: int = 7, start_ms: int = START_MS) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    segment = 3000
    drifts = np.array([0.0006, 0.0, -0.0006, 0.0003, 0.0])
    vols = np.array([0.003, 0.002, 0.004, 0.006, 0.0025])
    idx = (np.arange(n) // segment) % len(drifts)
    rets = rng.normal(drifts[idx], vols[idx])
    # Occasional shocks to exercise the abnormal regime.
    shocks = rng.random(n) < 0.0015
    rets[shocks] += rng.choice([-1.0, 1.0], shocks.sum()) * 0.04
    close = 40_000.0 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[40_000.0], close[:-1]])
    spread = np.abs(rng.normal(0, vols[idx] / 2)) * close
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.lognormal(3.0, 0.5, n) * (1.0 + 30.0 * np.abs(rets))
    # Taker share leans with the bar direction, as it does in real flow.
    share = np.clip(0.5 + 40.0 * rets + rng.normal(0, 0.05, n), 0.02, 0.98)
    return pd.DataFrame(
        {
            "open_time_ms": start_ms + np.arange(n, dtype=np.int64) * Timeframe.M15.ms,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "taker_buy_base_volume": volume * share,
        }
    )


def resample(df: pd.DataFrame, tf: Timeframe) -> pd.DataFrame:
    """Exact OHLCV resample of complete buckets only."""
    bucket = df["open_time_ms"] // tf.ms * tf.ms
    g = df.groupby(bucket)
    out = pd.DataFrame(
        {
            "open_time_ms": g["open_time_ms"].first() // tf.ms * tf.ms,
            "open": g["open"].first(),
            "high": g["high"].max(),
            "low": g["low"].min(),
            "close": g["close"].last(),
            "volume": g["volume"].sum(),
            "taker_buy_base_volume": g["taker_buy_base_volume"].sum(),
            "count": g.size(),
        }
    )
    per = tf.ms // Timeframe.M15.ms
    out = out[out["count"] == per].drop(columns="count")
    return out.reset_index(drop=True)


def synthetic_market(n_15m: int, seed: int = 7) -> dict[Timeframe, pd.DataFrame]:
    m15 = synthetic_15m(n_15m, seed)
    return {
        Timeframe.M15: m15,
        Timeframe.H1: resample(m15, Timeframe.H1),
        Timeframe.H4: resample(m15, Timeframe.H4),
    }
