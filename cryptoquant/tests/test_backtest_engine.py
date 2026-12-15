"""Trade simulator: fills, exits, costs and sizing against hand-computed values."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cryptoquant.backtest.engine import (
    FillCosts,
    MarketArrays,
    Sizing,
    simulate,
    simulate_state,
)
from cryptoquant.backtest.metrics import (
    deflated_sharpe,
    episode_bootstrap,
    episode_ids,
    equity_stats,
    probabilistic_sharpe,
    trade_stats,
    trial_moments,
)
from cryptoquant.config import CostConfig, ExitRulesConfig

BAR = 900_000
COSTS = CostConfig(
    taker_fee_bps=10.0,
    maker_fee_bps=10.0,
    latency_slippage_bps=1.0,
    modelled_half_spread_bps=0.5,
    modelled_impact_bps=0.5,
    latency_ms=250,
)
FC = FillCosts.from_config(COSTS)
TREND = ExitRulesConfig(stop_atr=2.0, reward_risk=2.0, max_hold_bars=10)


def market(
    bars: list[tuple[float, float, float, float]],
    atr: float = 1.0,
    bb_mid: list[float] | None = None,
) -> MarketArrays:
    n = len(bars)
    a = np.array(bars, dtype=float)
    return MarketArrays(
        time_ms=np.arange(n, dtype=np.int64) * BAR,
        open=a[:, 0],
        high=a[:, 1],
        low=a[:, 2],
        close=a[:, 3],
        atr=np.full(n, atr),
        bb_mid=np.array(bb_mid if bb_mid is not None else [np.inf] * n, dtype=float),
        regime=np.full(n, "weak_bullish"),
    )


def flat(n: int, px: float = 100.0) -> list[tuple[float, float, float, float]]:
    return [(px, px + 0.5, px - 0.5, px)] * n


def entries(n: int, *idx: int) -> np.ndarray:
    e = np.zeros(n, dtype=bool)
    e[list(idx)] = True
    return e


def run(m: MarketArrays, e: np.ndarray, rules: ExitRulesConfig = TREND, **kw: object):
    return simulate(m, e, rules, kw.pop("costs", FC), start_ms=0, end_ms=len(m) * BAR, **kw)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- costs


def test_cost_components_counted_once() -> None:
    assert FillCosts.price_bps(FC.market_buy) == pytest.approx(2.0)  # 0.5 + 0.5 + 1
    assert FillCosts.fee_bps(FC.market_buy) == 10.0
    assert FC.market_buy.total_bps == pytest.approx(12.0)
    assert FC.limit_sell.total_bps == pytest.approx(10.0)
    assert FillCosts.price_bps(FC.limit_sell) == 0.0
    gross = FillCosts.from_config(COSTS, 0.0, 0.0)
    assert gross.market_buy.total_bps == 0.0 and gross.limit_sell.total_bps == 0.0
    stressed = FillCosts.from_config(COSTS, 2.0, 4.0)
    assert FillCosts.fee_bps(stressed.market_sell) == 20.0
    assert FillCosts.price_bps(stressed.market_sell) == pytest.approx(8.0)


# --------------------------------------------------------------------------- exits


def test_take_profit_hand_computed() -> None:
    bars = flat(12)
    bars[2] = (100.0, 105.0, 99.5, 104.5)  # high above tp = 100 + 2*2 = 104
    res = run(market(bars), entries(12, 0))
    t = res.trades.iloc[0]
    assert (t.signal_idx, t.entry_idx, t.exit_idx, t.reason) == (0, 1, 2, "take_profit")
    assert t.stop == 98.0 and t.take_profit == 104.0
    assert t.entry_fill == pytest.approx(100.0 * 1.0002)
    assert t.exit_fill == pytest.approx(104.0)  # limit: no price cost
    expected = 104.0 * (1 - 0.001) / (100.0 * 1.0002 * 1.001) - 1
    assert t.net_ret == pytest.approx(expected)
    assert t.gross_ret == pytest.approx(0.04)


def test_touching_take_profit_is_not_a_fill() -> None:
    bars = flat(12)
    bars[2] = (100.0, 104.0, 99.5, 103.0)
    res = run(market(bars), entries(12, 0))
    assert res.trades.iloc[0].reason == "time"


def test_stop_and_gap_through_stop() -> None:
    bars = flat(12)
    bars[3] = (99.0, 99.5, 97.0, 97.5)  # trades through 98
    t = run(market(bars), entries(12, 0)).trades.iloc[0]
    assert t.reason == "stop" and t.exit_ref == 98.0
    assert t.exit_fill == pytest.approx(98.0 * (1 - 0.0002))
    bars[3] = (96.0, 96.5, 95.0, 95.5)  # opens below the stop: filled at the open
    t = run(market(bars), entries(12, 0)).trades.iloc[0]
    assert t.reason == "stop_gap" and t.exit_ref == 96.0


def test_same_bar_stop_and_target_assumes_stop() -> None:
    bars = flat(12)
    bars[2] = (100.0, 105.0, 97.0, 101.0)
    t = run(market(bars), entries(12, 0)).trades.iloc[0]
    assert t.reason == "stop" and bool(t.ambiguous)
    assert (
        trade_stats(run(market(bars), entries(12, 0)).trades, gap_bars=4, samples=100, seed=1)[
            "ambiguous_bars"
        ]
        == 1
    )


def test_gap_up_through_take_profit_fills_at_limit() -> None:
    bars = flat(12)
    bars[2] = (106.0, 107.0, 105.0, 106.5)
    t = run(market(bars), entries(12, 0)).trades.iloc[0]
    assert t.reason == "take_profit" and t.exit_ref == 104.0


def test_time_stop_exits_at_next_open() -> None:
    bars = flat(15)
    bars[11] = (101.0, 101.5, 100.5, 101.0)
    t = run(market(bars), entries(15, 0)).trades.iloc[0]
    # Held bars 1..10 (max_hold 10), sold at the open of bar 11.
    assert (t.reason, t.exit_idx, t.exit_ref, t.bars_held) == ("time", 11, 101.0, 10)
    assert t.net_ret == pytest.approx(101 * (1 - 0.0002) * (1 - 0.001) / (100 * 1.0002 * 1.001) - 1)


def test_mean_reversion_target_exits_next_open() -> None:
    bars = flat(12)
    mid = [101.0] * 12
    bars[3] = (100.0, 101.5, 99.8, 101.2)  # closes above the mid
    bars[4] = (101.1, 101.4, 100.9, 101.0)
    rules = ExitRulesConfig(stop_atr=2.0, target="bb_mid", max_hold_bars=10)
    t = run(market(bars, bb_mid=mid), entries(12, 0), rules).trades.iloc[0]
    assert (t.reason, t.exit_idx, t.exit_ref) == ("target", 4, 101.1)


def test_period_end_closes_at_last_close() -> None:
    bars = flat(5)
    bars[4] = (100.0, 100.5, 99.5, 100.3)
    m = market(bars)
    res = run(m, entries(5, 1), sizing=Sizing(1000.0, 0.5, 100.0, 1e-5, 5.0))
    t = res.trades.iloc[0]
    assert t.reason == "period_end" and t.exit_ref == 100.3
    # Final equity includes the exit costs: initial + realised pnl.
    assert res.equity.iloc[-1] == pytest.approx(1000.0 + t.pnl)


def test_one_position_at_a_time_and_reentry_after_exit() -> None:
    bars = flat(30)
    bars[3] = (99.0, 99.5, 97.0, 97.5)  # stop of the first trade during bar 3
    res = run(market(bars), entries(30, 0, 1, 2, 3, 20))
    t = res.trades
    assert list(t.signal_idx) == [0, 3, 20]  # 1, 2 ignored while in position; 3 allowed
    assert t.iloc[1].entry_idx == 4


def test_signal_on_last_bar_is_not_traded() -> None:
    res = run(market(flat(5)), entries(5, 4))
    assert res.trades.empty


def test_no_lookahead_truncation() -> None:
    rng = np.random.default_rng(3)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, 600)))
    bars = [(p, p * 1.003, p * 0.997, p * (1 + rng.normal(0, 0.001))) for p in px]
    m = market(bars, atr=0.4)
    e = rng.random(600) < 0.05
    full = run(m, e).trades
    cut = 400 * BAR
    part = simulate(m, e, TREND, FC, start_ms=0, end_ms=cut).trades
    done = full[full.exit_idx < 399]
    pd.testing.assert_frame_equal(
        done.reset_index(drop=True), part[part.exit_idx < 399].reset_index(drop=True)
    )


# --------------------------------------------------------------------------- sizing


def test_sizing_risk_cap_step_and_minimum() -> None:
    m = market(flat(12), atr=0.25)  # stop distance 0.5% -> risk sizing wants 100% equity
    s = Sizing(27.0, 0.5, 100.0, 1e-5, 5.0)
    t = run(m, entries(12, 0), sizing=s).trades.iloc[0]
    assert t.notional <= 27.0 / 1.001 + 1e-9
    assert math.isclose(t.qty / 1e-5, round(t.qty / 1e-5), abs_tol=1e-6)
    m2 = market(flat(12), atr=5.0)  # stop 10% -> risk sizing 0.5%/10% = 5% of equity
    res = run(m2, entries(12, 0), sizing=s)  # 1.35 USDT < 5 USDT minimum: skipped
    assert res.trades.empty and res.skipped_min_notional == 1


def test_equity_curve_accounts_every_trade() -> None:
    bars = flat(40)
    bars[2] = (100.0, 105.0, 99.5, 104.5)
    bars[15] = (99.0, 99.5, 97.0, 97.5)
    res = run(market(bars), entries(40, 0, 12), sizing=Sizing(1000.0, 1.0, 100.0, 1e-5, 5.0))
    assert len(res.trades) == 2
    assert res.equity.iloc[-1] == pytest.approx(1000.0 + res.trades.pnl.sum())


def test_buy_and_hold_state_benchmark() -> None:
    bars = flat(10)
    bars[-1] = (110.0, 110.5, 109.5, 110.0)
    res = simulate_state(
        market(bars),
        np.ones(10, dtype=bool),
        FC,
        start_ms=0,
        end_ms=10 * BAR,
        sizing=Sizing(1000.0, 0.5, 100.0, 1e-5, 5.0),
    )
    t = res.trades.iloc[0]
    assert (t.entry_idx, t.reason, t.exit_ref) == (1, "period_end", 110.0)
    state = np.array([0, 1, 1, 0, 0, 1, 0, 0, 0, 0], dtype=bool)
    res = simulate_state(
        market(flat(10)),
        state,
        FC,
        start_ms=0,
        end_ms=10 * BAR,
        sizing=Sizing(1000.0, 0.5, 100.0, 1e-5, 5.0),
    )
    assert list(zip(res.trades.entry_idx, res.trades.exit_idx, strict=True)) == [(2, 4), (6, 7)]


# --------------------------------------------------------------------------- metrics


def test_episodes_group_close_trades() -> None:
    t = pd.DataFrame({"entry_idx": [10, 15, 200, 205, 500], "exit_idx": [12, 20, 202, 210, 510]})
    assert list(episode_ids(t, 96)) == [0, 0, 1, 1, 2]
    assert list(episode_ids(t, 0)) == [0, 1, 2, 3, 4]


def test_episode_bootstrap_is_deterministic_and_brackets_mean() -> None:
    rng = np.random.default_rng(0)
    v = rng.normal(0.001, 0.01, 300)
    eps = np.repeat(np.arange(100), 3)
    a = episode_bootstrap(v, eps, samples=2000, seed=7)
    b = episode_bootstrap(v, eps, samples=2000, seed=7)
    assert a == b
    assert a["ci_low"] < a["mean"] < a["ci_high"]
    neg = episode_bootstrap(-np.abs(v), eps, samples=500, seed=7)
    assert neg["p_mean_le_0"] == pytest.approx(1.0, abs=0.01)


def test_probabilistic_and_deflated_sharpe() -> None:
    rng = np.random.default_rng(1)
    good = rng.normal(0.002, 0.01, 1000)
    assert probabilistic_sharpe(good) > 0.99  # type: ignore[operator]
    assert probabilistic_sharpe(-good) < 0.01  # type: ignore[operator]
    trials = rng.normal(0, 0.05, 500)
    d = deflated_sharpe(good, *trial_moments(trials))
    assert d["sr0_daily"] > 0 and d["dsr"] < probabilistic_sharpe(good)  # type: ignore[operator]


def test_equity_stats_drawdown_and_returns() -> None:
    bars = flat(400)
    bars[3] = (99.0, 99.5, 97.0, 97.5)
    res = run(market(bars), entries(400, 0), sizing=Sizing(1000.0, 1.0, 100.0, 1e-5, 5.0))
    st = equity_stats(res, block=5, samples=200, seed=1)
    assert st["net_return"] == pytest.approx(res.trades.pnl.sum() / 1000.0)
    assert st["max_drawdown"] < 0 and st["cagr"] is None  # < 1 year
