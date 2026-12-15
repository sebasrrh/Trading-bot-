from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tests.synth import synthetic_market

import cryptoquant.signals.pipeline as pipe
from cryptoquant.config import AppConfig, IndicatorConfig, RegimeConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.core.types import Candle
from cryptoquant.db.repository import insert_candles
from cryptoquant.db.session import create_db_engine, init_db, make_session_factory, session_scope
from cryptoquant.signals.pipeline import (
    load_candle_frames,
    run_pipeline,
    summarize,
    truncate,
    truncation_check,
    warmup_ms,
)

N_BARS = 12_000  # 125 days of 15m bars


@pytest.fixture(scope="module")
def market() -> dict[Timeframe, pd.DataFrame]:
    return synthetic_market(N_BARS)


def _small_cfg(cfg: AppConfig) -> AppConfig:
    """Shorter percentile window so 125 synthetic days get past the warm-up."""
    return cfg.model_copy(
        update={"regime": RegimeConfig(vol_percentile_window_bars=300, vol_percentile_min_bars=100)}
    )


def test_pipeline_runs_and_exercises_regimes(
    cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]
) -> None:
    run = run_pipeline(_small_cfg(cfg), market)
    assert len(run.frame) == N_BARS
    regimes = set(run.frame["regime"])
    assert {"strong_bullish", "sideways", "unknown", "abnormal"} <= regimes
    assert {"weak_bearish", "strong_bearish"} & regimes
    for sig in run.signals.values():
        assert len(sig) == N_BARS
    trend = run.signals["mtf_trend_momentum_orderflow"]
    assert trend["long_signal"].sum() > 0
    # Long signals only ever in allowed regimes and never blocked.
    allowed = set(cfg.strategy.trend.allowed_regimes)
    assert set(run.frame.loc[trend["long_signal"], "regime"]) <= allowed
    assert (trend.loc[trend["long_signal"], "long_blocked"] == "").all()


def test_no_lookahead_truncation(cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]) -> None:
    c = _small_cfg(cfg)
    start = int(market[Timeframe.M15]["open_time_ms"].iloc[0])
    cuts = [start + k * Timeframe.M15.ms for k in (2_000, 5_003, 9_998, 11_111)]
    # A cut in the middle of a 4h bar is the case most likely to leak.
    cuts.append(start + 7_001 * Timeframe.M15.ms + Timeframe.M15.ms // 2)
    results = truncation_check(c, market, cuts)
    for res in results:
        assert res.ok, (res.cut_ms, res.mismatched_columns)


def test_truncation_check_detects_leak(
    cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]
) -> None:
    """Self-test: a deliberately leaky column must be caught."""
    c = _small_cfg(cfg)
    leaky = {tf: df.copy() for tf, df in market.items()}
    full = run_pipeline(c, leaky)
    full.frame["leak"] = full.frame["close"].shift(-1)
    original = pipe.run_pipeline

    def patched(cfg_: AppConfig, candles: dict[Timeframe, pd.DataFrame]) -> pipe.SignalRun:
        run = original(cfg_, candles)
        run.frame["leak"] = run.frame["close"].shift(-1)
        return run

    pipe.run_pipeline = patched
    try:
        start = int(market[Timeframe.M15]["open_time_ms"].iloc[0])
        res = truncation_check(c, leaky, [start + 5_000 * Timeframe.M15.ms], full=full)
    finally:
        pipe.run_pipeline = original
    assert res[0].mismatched_columns == ("leak",)


def test_truncate_drops_unfinished_bars(market: dict[Timeframe, pd.DataFrame]) -> None:
    start = int(market[Timeframe.M15]["open_time_ms"].iloc[0])
    cut = start + 5 * Timeframe.H1.ms + 30 * 60_000  # 05:30 after start
    part = truncate(market, cut)
    assert len(part[Timeframe.M15]) == 22
    assert len(part[Timeframe.H1]) == 5
    assert len(part[Timeframe.H4]) == 1


def test_start_sensitivity_converges(cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]) -> None:
    """Recursive indicators depend on where history starts; with enough warm-up the
    difference must be negligible (live runs load a finite window)."""
    c = _small_cfg(cfg)
    full = run_pipeline(c, market)
    offset = 4 * Timeframe.H4.ms * 30  # drop the first 30 4h bars
    start = int(market[Timeframe.M15]["open_time_ms"].iloc[0]) + offset
    later = {
        tf: df[df["open_time_ms"] >= start].reset_index(drop=True) for tf, df in market.items()
    }
    part = run_pipeline(c, later)
    tail = 500
    a = full.frame.iloc[-tail:].reset_index(drop=True)
    b = part.frame.iloc[-tail:].reset_index(drop=True)
    for col in ("rsi", "macd_hist", "atr", "h4_adx", "h1_ema_fast"):
        np.testing.assert_allclose(a[col], b[col], rtol=1e-6)
    assert (a["regime"] == b["regime"]).mean() > 0.99


def test_summarize_counts_only(cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]) -> None:
    run = run_pipeline(_small_cfg(cfg), market)
    s = summarize(run)
    assert s["decision_bars"] == N_BARS
    trend = s["strategies"]["mtf_trend_momentum_orderflow"]  # type: ignore[index]
    assert set(trend["long_condition_pass_rate"]) == {
        c.name for c in run.strategies["mtf_trend_momentum_orderflow"].conditions
    }
    assert "return" not in str(s)


def test_warmup_covers_percentile_window(cfg: AppConfig) -> None:
    assert warmup_ms(cfg) >= cfg.regime.vol_percentile_window_bars * Timeframe.H4.ms


def test_load_candle_frames_from_db(cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]) -> None:
    engine = create_db_engine(cfg.database.url)
    init_db(engine)
    factory = make_session_factory(engine)
    sym = cfg.market.symbol
    with session_scope(factory) as s:
        for tf, df in market.items():
            rows = df.iloc[:200]
            insert_candles(
                s,
                [
                    Candle(
                        exchange="binance",
                        symbol=sym,
                        timeframe=tf,
                        open_time_ms=int(r.open_time_ms),
                        open=float(r.open),
                        high=float(r.high),
                        low=float(r.low),
                        close=float(r.close),
                        volume=float(r.volume),
                        taker_buy_base_volume=float(r.taker_buy_base_volume),
                    )
                    for r in rows.itertuples()
                ],
            )
    start = int(market[Timeframe.M15]["open_time_ms"].iloc[0])
    end = start + 8 * Timeframe.H1.ms
    with session_scope(factory) as s:
        frames = load_candle_frames(s, sym, start, end)
    assert len(frames[Timeframe.M15]) == 32
    assert len(frames[Timeframe.H1]) == 8
    assert len(frames[Timeframe.H4]) == 2
    pd.testing.assert_series_equal(
        frames[Timeframe.H1]["close"], market[Timeframe.H1]["close"].iloc[:8], check_names=False
    )
    assert IndicatorConfig().ema_fast == cfg.indicators.ema_fast
