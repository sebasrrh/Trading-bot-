"""Performance metrics and uncertainty estimates (docs/BACKTEST_PROTOCOL.md section 6).

Trade-level statistics use each trade's net return on its own notional, so they do not
depend on position sizing. Portfolio statistics use the daily marked equity curve.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from cryptoquant.backtest.engine import DAY_MS, BacktestResult

YEAR_DAYS = 365.0
EULER_GAMMA = 0.5772156649015329


def episode_ids(trades: pd.DataFrame, gap_bars: int) -> np.ndarray:
    """Trades whose entry is fewer than ``gap_bars`` bars after the previous exit share
    an episode with it. Bars are counted as bar indices of the simulation."""
    if trades.empty:
        return np.zeros(0, dtype=int)
    entry = trades["entry_idx"].to_numpy(dtype=np.int64)
    exit_ = trades["exit_idx"].to_numpy(dtype=np.int64)
    new = np.ones(len(trades), dtype=bool)
    new[1:] = (entry[1:] - exit_[:-1]) >= gap_bars
    return np.cumsum(new) - 1


def episode_bootstrap(
    values: np.ndarray, episodes: np.ndarray, *, samples: int, seed: int
) -> dict[str, float | None]:
    """Mean of ``values`` with whole episodes resampled with replacement.

    Returns the 95% percentile interval and a one-sided p-value for mean <= 0:
    the share of bootstrap means at or below zero (percentile-bootstrap test).
    """
    n_ep = int(episodes.max()) + 1 if len(episodes) else 0
    if n_ep < 2:
        return {
            "mean": float(np.mean(values)) if len(values) else None,
            "ci_low": None,
            "ci_high": None,
            "p_mean_le_0": None,
            "episodes": n_ep,
        }
    sums = np.bincount(episodes, weights=values, minlength=n_ep)
    counts = np.bincount(episodes, minlength=n_ep).astype(float)
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    chunk = 1000
    for k in range(0, samples, chunk):
        m = min(chunk, samples - k)
        idx = rng.integers(0, n_ep, size=(m, n_ep))
        means[k : k + m] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.quantile(means, 0.025)),
        "ci_high": float(np.quantile(means, 0.975)),
        "p_mean_le_0": float((np.sum(means <= 0) + 1) / (samples + 1)),
        "episodes": n_ep,
    }


def trade_stats(trades: pd.DataFrame, *, gap_bars: int, samples: int, seed: int) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "episodes": 0}
    net = trades["net_ret"].to_numpy(dtype=float)
    gross = trades["gross_ret"].to_numpy(dtype=float)
    wins, losses = net[net > 0], net[net <= 0]
    eps = episode_ids(trades, gap_bars)
    boot = episode_bootstrap(net, eps, samples=samples, seed=seed)
    loss_sum = -losses.sum()
    t = stats.ttest_1samp(net, 0.0) if n > 2 else None
    return {
        "trades": n,
        "episodes": int(eps.max()) + 1,
        "mean_net_bps": float(net.mean() * 1e4),
        "median_net_bps": float(np.median(net) * 1e4),
        "mean_gross_bps": float(gross.mean() * 1e4),
        "mean_cost_bps": float(trades["cost_bps"].mean()),
        "win_rate": float(len(wins) / n),
        "avg_win_bps": float(wins.mean() * 1e4) if len(wins) else None,
        "avg_loss_bps": float(losses.mean() * 1e4) if len(losses) else None,
        "profit_factor": float(wins.sum() / loss_sum) if loss_sum > 0 else None,
        "expectancy_bps": float(net.mean() * 1e4),
        "best_bps": float(net.max() * 1e4),
        "worst_bps": float(net.min() * 1e4),
        "sum_net_log": float(np.log1p(net).sum()),
        "avg_bars_held": float(trades["bars_held"].mean()),
        "exit_reasons": {str(k): int(v) for k, v in trades["reason"].value_counts().items()},
        "ambiguous_bars": int(trades["ambiguous"].sum()),
        "bootstrap_mean_bps_ci95": (
            [boot["ci_low"] * 1e4, boot["ci_high"] * 1e4]
            if boot["ci_low"] is not None and boot["ci_high"] is not None
            else None
        ),
        "p_mean_le_0": boot["p_mean_le_0"],
        "t_stat": float(t.statistic) if t is not None else None,
    }


def _drawdown(eq: np.ndarray) -> tuple[np.ndarray, float]:
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    return dd, float(dd.min()) if len(dd) else 0.0


def sharpe_daily(r: np.ndarray) -> float | None:
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd) if sd > 0 else None


def sortino_daily(r: np.ndarray) -> float | None:
    downside = np.minimum(r, 0.0)
    dd = math.sqrt(float((downside**2).mean())) if len(r) else 0.0
    return float(r.mean() / dd) if dd > 0 else None


def block_bootstrap_sharpe(
    r: np.ndarray, *, mean_block: int, samples: int, seed: int
) -> list[float] | None:
    """Stationary bootstrap (Politis-Romano) 95% interval of the annualised Sharpe."""
    n = len(r)
    if n < 30 or r.std() == 0:
        return None
    rng = np.random.default_rng(seed)
    p = 1.0 / mean_block
    idx = np.empty((samples, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, samples)
    restart = rng.random((samples, n)) < p
    fresh = rng.integers(0, n, (samples, n))
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    x = r[idx]
    sd = x.std(axis=1, ddof=1)
    sr = np.where(sd > 0, x.mean(axis=1) / np.where(sd > 0, sd, 1.0), 0.0) * math.sqrt(YEAR_DAYS)
    return [float(np.quantile(sr, 0.025)), float(np.quantile(sr, 0.975))]


def probabilistic_sharpe(r: np.ndarray, sr_benchmark: float = 0.0) -> float | None:
    """Bailey & Lopez de Prado (2012). Daily, non-annualised Sharpe ratios."""
    n = len(r)
    sr = sharpe_daily(r)
    if sr is None or n < 3:
        return None
    g3 = float(stats.skew(r))
    g4 = float(stats.kurtosis(r, fisher=False))
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr**2
    if denom <= 0:
        return None
    return float(stats.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / math.sqrt(denom)))


def trial_moments(trial_sharpes: np.ndarray) -> tuple[int, float | None]:
    """Number of trials and the variance of their (daily) Sharpe ratios."""
    t = np.asarray(trial_sharpes, dtype=float)
    t = t[np.isfinite(t)]
    return len(t), (float(t.var(ddof=1)) if len(t) >= 2 else None)


def deflated_sharpe(r: np.ndarray, n_trials: int, var_trials: float | None) -> dict[str, Any]:
    """Deflated Sharpe ratio (Bailey & Lopez de Prado 2014): PSR against the expected
    maximum Sharpe of ``n_trials`` unskilled trials whose Sharpe ratios (daily,
    non-annualised) have variance ``var_trials``."""
    if n_trials < 2 or var_trials is None:
        return {"trials": n_trials, "sr0_daily": None, "dsr": None}
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    sr0 = math.sqrt(var_trials) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)
    return {"trials": n_trials, "sr0_daily": sr0, "dsr": probabilistic_sharpe(r, sr0)}


def equity_stats(res: BacktestResult, *, block: int, samples: int, seed: int) -> dict[str, Any]:
    daily = res.daily_equity
    if daily.empty or daily.isna().all():
        return {}
    eq = daily.to_numpy()
    start_eq = res.initial_equity
    eq_full = np.concatenate([[start_eq], eq])
    r = daily_returns(res)
    days = (res.end_ms - res.start_ms) / DAY_MS
    years = days / YEAR_DAYS
    total = eq[-1] / start_eq - 1.0
    dd, mdd = _drawdown(eq_full)
    # Longest stretch below a previous peak, in days.
    below = dd < 0
    longest, cur = 0, 0
    for b in below:
        cur = cur + 1 if b else 0
        longest = max(longest, cur)
    first_10 = np.flatnonzero(dd <= -0.10)
    sr = sharpe_daily(r)
    so = sortino_daily(r)
    in_pos = _exposure(res)
    notional = float(res.trades["notional"].sum() * 2) if not res.trades.empty else 0.0
    return {
        "days": days,
        "start_equity": start_eq,
        "end_equity": float(eq[-1]),
        "net_return": float(total),
        "cagr": float((1 + total) ** (1 / years) - 1) if years >= 1 and total > -1 else None,
        "max_drawdown": mdd,
        "max_drawdown_days": int(longest),
        "first_10pct_drawdown": (
            pd.to_datetime(int(daily.index[first_10[0] - 1]), unit="ms", utc=True)
            .date()
            .isoformat()
            if len(first_10) and first_10[0] >= 1
            else None
        ),
        "sharpe": sr * math.sqrt(YEAR_DAYS) if sr is not None else None,
        "sortino": so * math.sqrt(YEAR_DAYS) if so is not None else None,
        "sharpe_ci95": block_bootstrap_sharpe(r, mean_block=block, samples=samples, seed=seed),
        "psr_vs_0": probabilistic_sharpe(r),
        "exposure": in_pos,
        "turnover_per_year": notional / float(np.mean(eq_full)) / years if years > 0 else None,
        "skipped_min_notional": res.skipped_min_notional,
    }


def _exposure(res: BacktestResult) -> float:
    n = len(res.equity)
    if n == 0 or res.trades.empty:
        return 0.0
    held = int(res.trades["bars_held"].sum())
    return min(1.0, held / n)


def daily_returns(res: BacktestResult) -> np.ndarray:
    eq = res.daily_equity.to_numpy()
    full = np.concatenate([[res.initial_equity], eq])
    return np.asarray(full[1:] / full[:-1] - 1.0, dtype=float)
