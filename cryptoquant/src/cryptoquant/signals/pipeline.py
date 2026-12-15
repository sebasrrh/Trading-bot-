"""End-to-end signal evaluation: candles -> indicators -> regime -> strategies.

The same code path serves backtests (whole history at once) and live decisions (the
last row of a frame built from recent candles), so there is one implementation of each
rule. :func:`truncation_check` re-runs the pipeline on data cut at given times and
verifies that no earlier output changes: the look-ahead test the Phase 3 exit
criterion requires, runnable on real data.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.db.repository import load_candles
from cryptoquant.indicators.frames import build_decision_frame, candles_to_frame
from cryptoquant.regime.classifier import classify
from cryptoquant.signals.base import Strategy
from cryptoquant.signals.strategies import build_strategies

PIPELINE_TIMEFRAMES: tuple[Timeframe, ...] = (Timeframe.M15, Timeframe.H1, Timeframe.H4)
DECISION_TF = Timeframe.M15


@dataclass
class SignalRun:
    frame: pd.DataFrame
    strategies: dict[str, Strategy]
    signals: dict[str, pd.DataFrame] = field(default_factory=dict)


def warmup_ms(cfg: AppConfig) -> int:
    """History needed before the first evaluable decision bar.

    Dominated by the 4h volatility percentile window; the EMA-slow seed and the
    rolling windows on other timeframes are much shorter.
    """
    ind = cfg.indicators
    h4_bars = max(cfg.regime.vol_percentile_window_bars, ind.ema_slow + ind.gap_lookback_bars)
    return (h4_bars + 10) * Timeframe.H4.ms


def load_candle_frames(
    session: Session, symbol: str, start_ms: int, end_ms: int
) -> dict[Timeframe, pd.DataFrame]:
    """Candle frames whose bars are all final by ``end_ms`` (close <= end_ms)."""
    frames: dict[Timeframe, pd.DataFrame] = {}
    for tf in PIPELINE_TIMEFRAMES:
        rows = load_candles(session, symbol, tf, start_ms, end_ms - tf.ms)
        frames[tf] = candles_to_frame(rows)
    return frames


def run_pipeline(cfg: AppConfig, candles: dict[Timeframe, pd.DataFrame]) -> SignalRun:
    frame = build_decision_frame(
        candles,
        cfg.indicators,
        DECISION_TF,
        cfg.regime.vol_percentile_window_bars,
        cfg.regime.vol_percentile_min_bars,
    )
    frame["regime"] = classify(frame, cfg.regime)
    strategies = build_strategies(cfg)
    run = SignalRun(frame=frame, strategies=strategies)
    for name, strat in strategies.items():
        run.signals[name] = strat.evaluate(frame)
    return run


def truncate(candles: dict[Timeframe, pd.DataFrame], cut_ms: int) -> dict[Timeframe, pd.DataFrame]:
    """Keep only bars that are final at ``cut_ms``."""
    return {
        tf: df[df["open_time_ms"] + tf.ms <= cut_ms].reset_index(drop=True)
        for tf, df in candles.items()
    }


@dataclass(frozen=True)
class TruncationResult:
    cut_ms: int
    rows_compared: int
    mismatched_columns: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.mismatched_columns and self.rows_compared > 0


def _equal(a: pd.Series, b: pd.Series) -> bool:
    if a.dtype.kind in "fc" or b.dtype.kind in "fc":
        x = a.to_numpy(dtype=float)
        y = b.to_numpy(dtype=float)
        return bool(np.array_equal(np.isnan(x), np.isnan(y))) and bool(
            np.allclose(x[~np.isnan(x)], y[~np.isnan(y)], rtol=1e-9, atol=1e-9)
        )
    return bool((a.to_numpy() == b.to_numpy()).all())


def truncation_check(
    cfg: AppConfig,
    candles: dict[Timeframe, pd.DataFrame],
    cuts_ms: Iterable[int],
    full: SignalRun | None = None,
) -> list[TruncationResult]:
    """Compare the full run with runs on data truncated at each cut.

    Every decision row final by the cut must be identical in all indicator, regime
    and signal columns. Any difference means a computation used later data.
    """
    full = full or run_pipeline(cfg, candles)
    full_cols = _comparable(full)
    results = []
    for cut in cuts_ms:
        part = run_pipeline(cfg, truncate(candles, cut))
        part_cols = _comparable(part)
        n = len(part_cols)
        bad: list[str] = []
        if n:
            ref = full_cols.iloc[:n]
            if not (ref["open_time_ms"].to_numpy() == part_cols["open_time_ms"].to_numpy()).all():
                bad.append("open_time_ms")
            else:
                for col in part_cols.columns:
                    if not _equal(ref[col].reset_index(drop=True), part_cols[col]):
                        bad.append(col)
        results.append(TruncationResult(cut, n, tuple(bad)))
    return results


def _comparable(run: SignalRun) -> pd.DataFrame:
    parts = [run.frame.reset_index(drop=True)]
    for name, sig in run.signals.items():
        parts.append(sig.reset_index(drop=True).add_prefix(f"{name}:"))
    return pd.concat(parts, axis=1)


def summarize(run: SignalRun, start_ms: int | None = None) -> dict[str, object]:
    """Counts only: regimes, blocks and signals. No returns are computed here: judging
    a strategy by its outcomes belongs in the backtester with proper splits."""
    mask = run.frame["open_time_ms"] >= (start_ms if start_ms is not None else -1)
    frame = run.frame[mask]
    out: dict[str, object] = {
        "decision_bars": len(frame),
        "regimes": {str(k): int(v) for k, v in frame["regime"].value_counts().items()},
    }
    strategies: dict[str, object] = {}
    for name, sig in run.signals.items():
        s = sig[mask]
        strat = run.strategies[name]
        entry: dict[str, object] = {
            "strategy_id": strat.strategy_id,
            "long_signals": int(s["long_signal"].sum()),
            "short_signals_research_only": int(s["short_signal"].sum()),
            "long_blocked": {
                str(k): int(v) for k, v in s["long_blocked"].value_counts().items() if k
            },
            "long_condition_pass_rate": {
                c.name: round(float(s[f"long_{c.name}"].mean()), 4) for c in strat.conditions
            },
        }
        if "long_entry" in s.columns:
            entry["long_entries"] = {
                str(k): int(v) for k, v in s["long_entry"].value_counts().items() if k
            }
        by_year = (
            pd.to_datetime(frame.loc[s["long_signal"], "open_time_ms"], unit="ms", utc=True)
            .dt.year.value_counts()
            .sort_index()
        )
        entry["long_signals_by_year"] = {str(k): int(v) for k, v in by_year.items()}
        strategies[name] = entry
    out["strategies"] = strategies
    return out
