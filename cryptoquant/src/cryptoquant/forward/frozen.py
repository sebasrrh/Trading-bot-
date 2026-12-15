"""The frozen strategy and its fingerprint.

The fingerprint is a SHA-256 over (a) the source code of every function that decides
or prices a signal-ledger trade and (b) every configuration value the experiment
depends on. It is written once by ``forward-freeze``; every later run recomputes it and
refuses to run on any difference. Changing the strategy therefore cannot happen
silently: it requires a new freeze, which starts a new experiment.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from typing import Any

import numpy as np
import pandas as pd

from cryptoquant.backtest import engine as bt_engine
from cryptoquant.backtest import variants as bt_variants
from cryptoquant.config import AppConfig, IndicatorConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.indicators import core as ind_core
from cryptoquant.indicators.frames import candles_to_frame, compute_indicators
from cryptoquant.microstructure import costs as mcosts

STRATEGY_NAME = "ema_4h_crossover"
STRATEGY_VERSION = "forward-1"
H4 = Timeframe.H4
M15 = Timeframe.M15


def ema_state(h4: pd.DataFrame, ind: IndicatorConfig) -> pd.DataFrame:
    """The frozen rule. Long while the 4h EMA(fast) is above EMA(slow), evaluated on
    CLOSED 4h bars. Identical to the Phase 5 ``ema_4h_crossover`` benchmark state."""
    f = compute_indicators(h4, H4, ind)
    fast = f["ema_fast"].to_numpy(dtype=float)
    slow = f["ema_slow"].to_numpy(dtype=float)
    state = np.where(np.isfinite(fast) & np.isfinite(slow), fast > slow, False)
    return pd.DataFrame(
        {
            "open_time_ms": f["open_time_ms"].to_numpy(dtype=np.int64),
            "close_time_ms": f["open_time_ms"].to_numpy(dtype=np.int64) + H4.ms,
            "close": f["close"].to_numpy(dtype=float),
            "ema_fast": fast,
            "ema_slow": slow,
            "state": state.astype(bool),
        }
    )


def state_on_15m(m15: pd.DataFrame, states: pd.DataFrame, forward_start_ms: int) -> np.ndarray:
    """State known at each 15m close: from the last 4h bar closed by then, counting only
    4h bars that opened at or after the forward start (before the first forward
    decision the rule is flat)."""
    st = states[states["open_time_ms"] >= forward_start_ms]
    close15 = m15["open_time_ms"].to_numpy(dtype=np.int64) + M15.ms
    idx = np.searchsorted(st["close_time_ms"].to_numpy(), close15, side="right") - 1
    vals = st["state"].to_numpy(dtype=bool)
    return np.where(idx >= 0, vals[np.clip(idx, 0, None)], False)


def fingerprinted() -> tuple[Any, ...]:
    """Everything whose source is hashed: the signal rule and its pricing, the paper
    execution and gates, and the evaluation rule. Imported lazily (they import this
    module)."""
    from cryptoquant.backtest import metrics as bt_metrics  # noqa: PLC0415
    from cryptoquant.forward import report as fw_report  # noqa: PLC0415
    from cryptoquant.forward import step as fw_step  # noqa: PLC0415
    from cryptoquant.microstructure import gate as liq_gate  # noqa: PLC0415
    from cryptoquant.microstructure import impact as liq_impact  # noqa: PLC0415
    from cryptoquant.risk import gate as risk_gate  # noqa: PLC0415

    return (
        # signal ledger
        ema_state,
        state_on_15m,
        ind_core.ema,
        compute_indicators,
        candles_to_frame,
        bt_variants.benchmark_states,
        bt_engine.simulate_state,
        bt_engine.FillCosts,
        bt_engine._equity_curve,
        bt_engine._floor_qty,
        mcosts.modelled_side_cost,
        mcosts.stressed,
        # paper ledger and gates
        fw_step.ForwardStep,
        fw_step.PaperState,
        fw_step.apply_fill,
        risk_gate.PaperRiskGate,
        liq_gate.LiquidityGate,
        liq_impact,
        # evaluation
        fw_report.build,
        fw_report.paper_result,
        fw_report._completed,
        fw_report._costs,
        fw_report._accuracy,
        fw_report.evaluate,
        bt_metrics.trade_stats,
        bt_metrics.equity_stats,
        bt_metrics.episode_bootstrap,
    )


def experiment_config(cfg: AppConfig) -> dict[str, Any]:
    """Every configuration value the experiment depends on."""
    return {
        "strategy": {
            "name": STRATEGY_NAME,
            "version": STRATEGY_VERSION,
            "ema_fast": cfg.indicators.ema_fast,
            "ema_slow": cfg.indicators.ema_slow,
            "timeframe": H4.value,
        },
        "indicators": cfg.indicators.model_dump(mode="json"),
        "costs": cfg.costs.model_dump(mode="json"),
        "risk": cfg.risk.model_dump(mode="json"),
        "liquidity": cfg.liquidity.model_dump(mode="json"),
        "forward": cfg.forward.model_dump(mode="json"),
        "sizing": {
            "initial_capital": cfg.account.initial_capital,
            "initial_capital_currency": cfg.account.initial_capital_currency,
            "mxn_per_quote": cfg.account.mxn_per_quote,
            "qty_step": cfg.backtest.qty_step,
            "min_notional_quote": cfg.backtest.min_notional_quote,
        },
        "market": {"exchange": cfg.market.exchange, "symbol": cfg.market.symbol},
        "evaluation": {
            "episode_gap_bars": cfg.backtest.episode_gap_bars,
            "bootstrap_samples": cfg.backtest.bootstrap_samples,
            "block_bootstrap_mean_days": cfg.backtest.block_bootstrap_mean_days,
            "block_bootstrap_samples": cfg.backtest.block_bootstrap_samples,
            "seed": cfg.backtest.seed,
        },
    }


def fingerprint(cfg: AppConfig) -> dict[str, str]:
    code = hashlib.sha256()
    for obj in fingerprinted():
        code.update(inspect.getsource(obj).encode())
    conf = hashlib.sha256(
        json.dumps(experiment_config(cfg), sort_keys=True, separators=(",", ":")).encode()
    )
    combined = hashlib.sha256((code.hexdigest() + conf.hexdigest()).encode()).hexdigest()
    return {
        "code_sha256": code.hexdigest(),
        "config_sha256": conf.hexdigest(),
        "fingerprint": combined,
    }


def initial_equity(cfg: AppConfig) -> float:
    return cfg.account.initial_capital / cfg.account.mxn_per_quote
