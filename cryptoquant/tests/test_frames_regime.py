from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from cryptoquant.config import AppConfig, RegimeConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.core.types import Regime
from cryptoquant.indicators.frames import align, candles_to_frame
from cryptoquant.regime.classifier import REQUIRED_COLUMNS, classify

M15 = Timeframe.M15.ms
H1 = Timeframe.H1.ms


@dataclass
class _Row:
    open_time_ms: int
    open: float = 1.0
    high: float = 1.0
    low: float = 1.0
    close: float = 1.0
    volume: float = 1.0
    taker_buy_base_volume: float | None = None


def test_candles_to_frame_rejects_disorder() -> None:
    df = candles_to_frame([_Row(0), _Row(M15)])
    assert np.isnan(df["taker_buy_base_volume"]).all()
    with pytest.raises(ValueError):
        candles_to_frame([_Row(M15), _Row(0)])
    with pytest.raises(ValueError):
        candles_to_frame([_Row(0), _Row(0)])


def _dec(n: int) -> pd.DataFrame:
    t = np.arange(n, dtype=np.int64) * M15
    return pd.DataFrame({"open_time_ms": t, "available_at_ms": t + M15})


def test_align_only_uses_closed_higher_bars() -> None:
    dec = _dec(8)  # 00:00 .. 01:45
    h1 = pd.DataFrame({"open_time_ms": [0, H1], "available_at_ms": [H1, 2 * H1], "x": [1.0, 2.0]})
    out = align(dec, Timeframe.M15, h1, Timeframe.H1, columns=["x"], prefix="h1_")
    # Decisions at 00:15..00:45 closes: no 1h bar final yet.
    assert out["h1_x"].iloc[:3].isna().all()
    # 00:45-01:00 bar closes at 01:00 together with the first 1h bar.
    assert out["h1_x"].iloc[3] == 1.0
    assert (out["h1_x"].iloc[4:7] == 1.0).all()
    # Second 1h bar (01:00-02:00) only at the 02:00 close.
    assert out["h1_x"].iloc[7] == 2.0


def test_align_rejects_stale_higher_bars() -> None:
    dec = _dec(12)
    # 1h bar for 01:00-02:00 is missing: the 00:00 bar must not be reused after 01:45.
    h1 = pd.DataFrame(
        {"open_time_ms": [0, 2 * H1], "available_at_ms": [H1, 3 * H1], "x": [1.0, 3.0]}
    )
    out = align(dec, Timeframe.M15, h1, Timeframe.H1, columns=["x"], prefix="h1_")
    assert out["h1_x"].iloc[6] == 1.0  # 01:45 close: 45 minutes old, acceptable
    assert np.isnan(out["h1_x"].iloc[7]) and bool(out["h1_stale"].iloc[7])
    assert out["h1_x"].iloc[11] == 3.0


# ----------------------------------------------------------------------- regime


def _regime_row(**overrides: float) -> dict[str, float]:
    row = {
        "h4_close": 110.0,
        "h4_ema_fast": 105.0,
        "h4_ema_slow": 100.0,
        "h4_adx": 30.0,
        "h4_plus_di": 30.0,
        "h4_minus_di": 10.0,
        "h4_structure": 1.0,
        "h4_atr_pct_pctile": 0.5,
        "h1_tr_atr": 1.0,
        "ret_z": 1.0,
    }
    row.update(overrides)
    return row


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, Regime.STRONG_BULLISH),
        ({"h4_structure": 0.0}, Regime.WEAK_BULLISH),
        ({"h4_adx": 22.0}, Regime.WEAK_BULLISH),
        ({"h4_adx": 15.0}, Regime.SIDEWAYS),
        ({"h4_close": 99.0}, Regime.SIDEWAYS),  # mixed alignment
        (
            {
                "h4_close": 90.0,
                "h4_ema_fast": 95.0,
                "h4_plus_di": 10.0,
                "h4_minus_di": 30.0,
                "h4_structure": -1.0,
            },
            Regime.STRONG_BEARISH,
        ),
        ({"h4_close": 90.0, "h4_ema_fast": 95.0}, Regime.WEAK_BEARISH),
        ({"h4_atr_pct_pctile": 0.95}, Regime.HIGH_VOLATILITY),
        ({"h1_tr_atr": 5.0, "h4_atr_pct_pctile": 0.95}, Regime.ABNORMAL),
        ({"ret_z": 7.0}, Regime.ABNORMAL),
        ({"h4_adx": float("nan"), "ret_z": 9.0}, Regime.UNKNOWN),
    ],
)
def test_regime_rules(overrides: dict[str, float], expected: Regime) -> None:
    frame = pd.DataFrame([_regime_row(**overrides)])
    assert classify(frame, RegimeConfig()).iloc[0] == expected.value


def test_regime_requires_columns() -> None:
    with pytest.raises(ValueError):
        classify(pd.DataFrame([{"h4_close": 1.0}]), RegimeConfig())
    assert "h4_atr_pct_pctile" in REQUIRED_COLUMNS


def test_regime_config_validation(cfg: AppConfig) -> None:
    with pytest.raises(ValueError):
        RegimeConfig(adx_trend_min=30.0, adx_strong_min=20.0)
    with pytest.raises(ValueError):
        RegimeConfig(vol_percentile_window_bars=100, vol_percentile_min_bars=200)
    assert cfg.regime.adx_strong_min >= cfg.regime.adx_trend_min
