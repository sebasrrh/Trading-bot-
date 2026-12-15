"""End-to-end study on synthetic candles: structure, seal and no test-data leakage."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from tests.synth import START_MS, synthetic_market

from cryptoquant.backtest.engine import FillCosts
from cryptoquant.backtest.report import decide, render
from cryptoquant.backtest.study import (
    Evaluator,
    SealedPeriodError,
    check_access,
    prepare,
    run_study,
)
from cryptoquant.config import (
    AppConfig,
    BacktestConfig,
    BacktestPeriod,
    MeanReversionConfig,
    RegimeConfig,
    StrategyConfig,
    TrendStrategyConfig,
)
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.signals.pipeline import truncate

DAY = 86_400_000


@pytest.fixture(scope="module")
def market() -> dict[Timeframe, pd.DataFrame]:
    return synthetic_market(14_000)  # ~146 days from 2024-01-01


def _cfg(cfg: AppConfig) -> AppConfig:
    bt = BacktestConfig(
        periods=(
            BacktestPeriod(name="train", start="2024-01-20", end="2024-03-15"),
            BacktestPeriod(name="validation", start="2024-03-15", end="2024-04-20"),
            BacktestPeriod(name="test", start="2024-04-20", end="2024-05-30"),
        ),
        bootstrap_samples=200,
        block_bootstrap_samples=100,
        random_null_simulations=20,
        walk_forward_first_fold="2024-02-01",
        walk_forward_fold_months=1,
        walk_forward_min_trades=1,
        grids={
            "mtf_trend_momentum_orderflow": {"rsi_min": (45.0, 50.0), "stop_atr": (2.0,)},
            "mean_reversion": {"rsi_max": (30.0, 35.0), "max_hold_bars": (32,)},
        },
    )
    return cfg.model_copy(
        update={
            "regime": RegimeConfig(vol_percentile_window_bars=300, vol_percentile_min_bars=100),
            "strategy": StrategyConfig(
                experimental=("mean_reversion",),
                trend=TrendStrategyConfig(relvol_min=0.8, taker_buy_ratio_min=0.45),
                mean_reversion=MeanReversionConfig(rsi_max=35.0, vwap_dev_atr_min=0.5),
            ),
            "backtest": bt,
        }
    )


def test_seal_refuses_overlap(cfg: AppConfig) -> None:
    c = _cfg(cfg)
    test = c.backtest.period("test")
    check_access(c, START_MS, test.start_ms, unsealed=False)  # ends exactly at the seal
    with pytest.raises(SealedPeriodError):
        check_access(c, START_MS, test.start_ms + 1, unsealed=False)
    check_access(c, START_MS, test.end_ms, unsealed=True)


def test_test_scope_requires_unseal(cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]) -> None:
    with pytest.raises(SealedPeriodError):
        run_study(_cfg(cfg), market, "test")


def test_evaluator_cannot_read_the_sealed_period(
    cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]
) -> None:
    c = _cfg(cfg)
    ev = Evaluator(prepare(c, market), unsealed=False)
    entries = np.zeros(len(ev.prep.arrays), dtype=bool)
    rules = c.backtest.exits["mean_reversion"]
    with pytest.raises(SealedPeriodError):
        ev.run(entries, rules, c.backtest.period("test").start_ms, c.backtest.period("test").end_ms)


def test_dev_study_structure_and_no_test_data(
    cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]
) -> None:
    c = _cfg(cfg)
    res = run_study(c, market, "dev")
    assert res["data"]["data_end"] <= "2024-04-20"
    assert set(res["periods"]) == {"train", "validation"}
    json.dumps(res)  # serialisable for the report
    for name, block in res["strategies"].items():
        assert set(block["periods"]) == {"train", "validation"}
        tr = block["periods"]["train"]
        assert {"main", "variants", "costs", "random_null", "by_regime", "deflated_sharpe"} <= set(
            tr
        )
        assert len(tr["costs"]) == 16
        assert block["grid"]["configs"] == 2
        for fold in block["walk_forward"]["folds"]:
            assert fold["end"] <= "2024-04-20"
            assert fold["decision"] in ("TRADE", "NO_TRADE")
        # Gross (0, 0) is never worse than base costs.
        costs = {(r["fee_mult"], r["slippage_mult"]): r for r in tr["costs"]}
        if costs[(0.0, 0.0)]["trades"] and costs[(1.0, 1.0)]["trades"]:
            assert costs[(0.0, 0.0)]["mean_net_bps"] >= costs[(1.0, 1.0)]["mean_net_bps"], name
    bench = res["benchmarks"]["train"]
    assert bench["buy_and_hold"]["trades"] == 1 and bench["no_trade"]["net_return"] == 0.0


def test_dev_results_do_not_depend_on_later_data(
    cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]
) -> None:
    """The dev run on the full candles equals the dev run on candles cut at the seal."""
    c = _cfg(cfg)
    a = run_study(c, market, "dev")
    b = run_study(c, truncate(market, c.backtest.period("test").start_ms), "dev")
    for d in (a, b):
        d.pop("generated_at")
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def test_test_scope_runs_when_unsealed(
    cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]
) -> None:
    c = _cfg(cfg)
    res = run_study(c, market, "test", unsealed=True, trials={"mean_reversion": (2, 1e-4)})
    assert set(res["periods"]) == {"test"}
    for block in res["strategies"].values():
        for fold in block["walk_forward"]["folds"]:
            assert fold["start"] >= "2024-04-20"
    assert FillCosts.from_config(c.costs).market_buy.total_bps == pytest.approx(12.0)


def test_report_and_decision_rule(cfg: AppConfig, market: dict[Timeframe, pd.DataFrame]) -> None:
    c = _cfg(cfg)
    dev = run_study(c, market, "dev")
    pending = decide("mean_reversion", dev, None)
    assert pending["verdict"].startswith("PENDING")
    test = run_study(c, market, "test", unsealed=True, trials={"mean_reversion": (2, 1e-4)})
    for name in dev["strategies"]:
        d = decide(name, dev, test)
        assert d["verdict"] in ("ADVANCE", "INCONCLUSIVE", "REJECT")
        assert len(d["criteria"]) == 6
        m = test["strategies"][name]["periods"]["test"]["main"]["trade"].get("mean_net_bps")
        if m is None or m <= 0:
            assert d["verdict"] == "REJECT"
    md = render(dev, test)
    assert "## Verdict" in md and "Walk-forward" in md
