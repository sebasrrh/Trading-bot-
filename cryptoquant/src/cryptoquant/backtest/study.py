"""The Phase 5 study: everything in docs/BACKTEST_PROTOCOL.md, in one reproducible run.

Two scopes:

* ``dev``: train and validation periods, the parameter grid and the walk-forward folds
  before the sealed period. The candles are cut at the start of the sealed period
  before anything is computed, so the dev scope cannot see test data.
* ``test``: the sealed period, evaluated once with configurations fixed in advance.
  Requires an explicit unseal flag; the CLI records the access in ``holdout_access``.
"""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from cryptoquant.backtest.engine import (
    BacktestResult,
    FillCosts,
    MarketArrays,
    Sizing,
    simulate,
    simulate_state,
)
from cryptoquant.backtest.metrics import (
    daily_returns,
    deflated_sharpe,
    equity_stats,
    sharpe_daily,
    trade_stats,
    trial_moments,
)
from cryptoquant.backtest.variants import (
    VARIANTS,
    benchmark_states,
    condition_entries,
    random_eligible,
)
from cryptoquant.config import AppConfig, BacktestPeriod, ExitRulesConfig
from cryptoquant.core.errors import CryptoQuantError
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.signals.base import Strategy
from cryptoquant.signals.pipeline import run_pipeline, truncate


class SealedPeriodError(CryptoQuantError):
    """An evaluation touched the sealed test period without unsealing it."""


Progress = Callable[[str], None]


@dataclass
class Prepared:
    cfg: AppConfig
    frame: pd.DataFrame
    arrays: MarketArrays
    strategies: dict[str, Strategy]
    signals: dict[str, pd.DataFrame]
    data_end_ms: int


def prepare(cfg: AppConfig, candles: dict[Timeframe, pd.DataFrame]) -> Prepared:
    run = run_pipeline(cfg, candles)
    frame = run.frame.reset_index(drop=True)
    end = int(frame["open_time_ms"].iloc[-1]) + Timeframe.M15.ms if len(frame) else 0
    return Prepared(
        cfg=cfg,
        frame=frame,
        arrays=MarketArrays.from_frame(frame),
        strategies=run.strategies,
        signals={k: v.reset_index(drop=True) for k, v in run.signals.items()},
        data_end_ms=end,
    )


def sizing_for(cfg: AppConfig) -> Sizing:
    return Sizing(
        initial_equity=cfg.account.initial_capital / cfg.account.mxn_per_quote,
        risk_per_trade_pct=cfg.risk.risk_per_trade_pct,
        max_exposure_pct=cfg.risk.max_exposure_pct,
        qty_step=cfg.backtest.qty_step,
        min_notional=cfg.backtest.min_notional_quote,
    )


def check_access(cfg: AppConfig, start_ms: int, end_ms: int, *, unsealed: bool) -> None:
    sealed = cfg.backtest.period(cfg.backtest.sealed_period)
    if start_ms < sealed.end_ms and end_ms > sealed.start_ms and not unsealed:
        raise SealedPeriodError(
            f"[{start_ms}, {end_ms}) overlaps the sealed period {sealed.name}; "
            "the test set is evaluated once, with an explicit unseal"
        )


# --------------------------------------------------------------------------- helpers


class Evaluator:
    def __init__(self, prep: Prepared, *, unsealed: bool) -> None:
        self.prep = prep
        self.cfg = prep.cfg
        self.bt = prep.cfg.backtest
        self.unsealed = unsealed
        self.sizing = sizing_for(prep.cfg)
        self.base_costs = FillCosts.from_config(prep.cfg.costs)

    def _bounds(self, start_ms: int, end_ms: int) -> tuple[int, int]:
        check_access(self.cfg, start_ms, end_ms, unsealed=self.unsealed)
        end_ms = min(end_ms, self.prep.data_end_ms)
        return start_ms, end_ms

    def run(
        self,
        entries: np.ndarray,
        rules: ExitRulesConfig,
        start_ms: int,
        end_ms: int,
        *,
        costs: FillCosts | None = None,
        sized: bool = True,
    ) -> BacktestResult:
        s, e = self._bounds(start_ms, end_ms)
        return simulate(
            self.prep.arrays,
            entries,
            rules,
            costs or self.base_costs,
            start_ms=s,
            end_ms=e,
            sizing=self.sizing if sized else None,
        )

    def stats(self, res: BacktestResult, *, uncertainty: bool = True) -> dict[str, Any]:
        bt = self.bt
        samples = bt.bootstrap_samples if uncertainty else 100
        out: dict[str, Any] = {
            "trade": trade_stats(
                res.trades, gap_bars=bt.episode_gap_bars, samples=samples, seed=bt.seed
            ),
        }
        out["portfolio"] = equity_stats(
            res,
            block=bt.block_bootstrap_mean_days,
            samples=bt.block_bootstrap_samples if uncertainty else 100,
            seed=bt.seed,
        )
        return out


def _strategy_with(base: Strategy, params: dict[str, Any]) -> Strategy:
    fields = type(base.params).model_fields
    upd = {k: v for k, v in params.items() if k in fields}
    new = type(base.params).model_validate({**base.params.model_dump(), **upd})
    return type(base)(new, base.indicators, base.regime_cfg)


def _rules_with(base: ExitRulesConfig, params: dict[str, Any]) -> ExitRulesConfig:
    upd = {k: v for k, v in params.items() if k in ExitRulesConfig.model_fields}
    return ExitRulesConfig.model_validate({**base.model_dump(), **upd})


def _ms_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, UTC).date().isoformat()


def _add_months(ms: int, months: int) -> int:
    d = datetime.fromtimestamp(ms / 1000, UTC)
    y, m = divmod(d.month - 1 + months, 12)
    return int(datetime(d.year + y, m + 1, 1, tzinfo=UTC).timestamp() * 1000)


def _light(trades: pd.DataFrame) -> dict[str, Any]:
    if trades.empty:
        return {"trades": 0, "mean_net_bps": None}
    net = trades["net_ret"].to_numpy(dtype=float)
    losses = -net[net <= 0].sum()
    return {
        "trades": len(net),
        "mean_net_bps": float(net.mean() * 1e4),
        "profit_factor": float(net[net > 0].sum() / losses) if losses > 0 else None,
        "win_rate": float((net > 0).mean()),
    }


def _by(trades: pd.DataFrame, key: pd.Series) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if trades.empty:
        return out
    for k, grp in trades.groupby(key.to_numpy()):
        net = grp["net_ret"].to_numpy(dtype=float)
        out[str(k)] = {
            "trades": len(net),
            "mean_net_bps": float(net.mean() * 1e4),
            "win_rate": float((net > 0).mean()),
            "sum_net_log": float(np.log1p(net).sum()),
        }
    return out


# --------------------------------------------------------------------------- study


def run_study(
    cfg: AppConfig,
    candles: dict[Timeframe, pd.DataFrame],
    scope: str,
    *,
    unsealed: bool = False,
    progress: Progress | None = None,
    trials: dict[str, tuple[int, float | None]] | None = None,
) -> dict[str, Any]:
    """``trials``: per strategy, (number of grid configurations, variance of their daily
    Sharpe on train) from the dev run, used for the deflated Sharpe on the test set."""
    if scope not in ("dev", "test"):
        raise ValueError("scope is 'dev' or 'test'")
    say = progress or (lambda _msg: None)
    bt = cfg.backtest
    sealed = bt.period(bt.sealed_period)
    if scope == "dev":
        # Physically remove the sealed period before computing anything.
        candles = truncate(candles, sealed.start_ms)
        periods = [p for p in bt.periods if p.name != sealed.name]
    else:
        if not unsealed:
            raise SealedPeriodError("the test scope needs an explicit unseal")
        periods = [sealed]
    t0 = time.time()
    prep = prepare(cfg, candles)
    ev = Evaluator(prep, unsealed=unsealed)
    say(f"pipeline ready: {len(prep.frame)} bars in {time.time() - t0:.1f}s")

    result: dict[str, Any] = {
        "scope": scope,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": {
            "first_bar": _ms_iso(int(prep.frame["open_time_ms"].iloc[0])),
            "data_end": _ms_iso(prep.data_end_ms),
            "bars": len(prep.frame),
        },
        "periods": {p.name: {"start": p.start, "end": p.end} for p in periods},
        "costs": {
            "market_side": ev.base_costs.market_buy.as_dict(),
            "limit_side": ev.base_costs.limit_sell.as_dict(),
        },
        "sizing": {
            "initial_equity_quote": ev.sizing.initial_equity,
            "risk_per_trade_pct": ev.sizing.risk_per_trade_pct,
            "max_exposure_pct": ev.sizing.max_exposure_pct,
        },
        "benchmarks": _benchmarks(ev, periods),
        "btc_by_regime": {p.name: _btc_by_regime(prep, p) for p in periods},
        "strategies": {},
    }
    for name in VARIANTS:
        if name not in prep.strategies:
            continue
        say(f"{name}: variants, costs, regimes")
        result["strategies"][name] = _strategy_block(
            ev, name, periods=periods, scope=scope, say=say, trials=trials
        )
    say(f"done in {time.time() - t0:.0f}s")
    return result


def _benchmarks(ev: Evaluator, periods: list[BacktestPeriod]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    states = benchmark_states(ev.prep.frame)
    for p in periods:
        s, e = ev._bounds(p.start_ms, p.end_ms)
        row: dict[str, Any] = {"no_trade": {"net_return": 0.0, "sharpe": None, "trades": 0}}
        for key, (desc, state) in states.items():
            res = simulate_state(
                ev.prep.arrays, state, ev.base_costs, start_ms=s, end_ms=e, sizing=ev.sizing
            )
            st = ev.stats(res)
            row[key] = {"description": desc, "trades": len(res.trades), **st["portfolio"]}
        out[p.name] = row
    return out


def _btc_by_regime(prep: Prepared, p: BacktestPeriod) -> dict[str, Any]:
    f = prep.frame
    mask = (f["open_time_ms"] >= p.start_ms) & (f["open_time_ms"] < p.end_ms)
    # Regime known at the close of bar t applies to the return from close t to t+1.
    nxt = np.log(f["close"].shift(-1) / f["close"])
    df = pd.DataFrame({"regime": f["regime"].astype(str), "r": nxt})[mask].dropna()
    total = len(df)
    out: dict[str, Any] = {}
    for k, grp in df.groupby("regime"):
        out[str(k)] = {
            "share_of_time": len(grp) / total if total else 0.0,
            "sum_log_return": float(grp["r"].sum()),
            "mean_daily_log_return": float(grp["r"].mean() * 96),
        }
    return out


def _strategy_block(
    ev: Evaluator,
    name: str,
    *,
    periods: list[BacktestPeriod],
    scope: str,
    say: Progress,
    trials: dict[str, tuple[int, float | None]] | None,
) -> dict[str, Any]:
    bt = ev.bt
    strat = ev.prep.strategies[name]
    sig = ev.prep.signals[name]
    rules = bt.exits[name]
    variants = VARIANTS[name]
    block: dict[str, Any] = {
        "strategy_id": strat.strategy_id,
        "exit_rules": rules.model_dump(),
        "periods": {},
    }
    full_entries = condition_entries(sig, variants[0].conditions)
    if not np.array_equal(full_entries, sig["long_signal"].to_numpy(dtype=bool)):
        raise AssertionError(f"{name}: full variant differs from the strategy's own signal")
    for p in periods:
        pb: dict[str, Any] = {}
        main = ev.run(full_entries, rules, p.start_ms, p.end_ms)
        pb["main"] = ev.stats(main)
        pb["variants"] = {}
        for v in variants:
            entries = condition_entries(sig, v.conditions)
            res = ev.run(entries, rules, p.start_ms, p.end_ms)
            st = ev.stats(res)
            pb["variants"][v.key] = {
                "description": v.description,
                "research_only": v.research_only,
                "conditions": list(v.conditions),
                **st,
            }
            if v.research_only:
                pb["variants"][v.key]["by_regime"] = _by(res.trades, res.trades["regime"])
        pb["by_regime"] = _by(main.trades, main.trades["regime"])
        years = pd.to_datetime(main.trades["entry_time_ms"], unit="ms", utc=True).dt.year
        pb["by_year"] = _by(main.trades, years)
        pb["costs"] = _cost_grid(ev, full_entries, rules, p)
        say(f"{name} {p.name}: random-entry null")
        pb["random_null"] = _random_null(ev, sig, rules, p, main)
        block["periods"][p.name] = pb
    say(f"{name}: parameter grid")
    grid = _grid(ev, name, rules, periods=periods, scope=scope, say=say)
    block["grid"] = grid["summary"]
    if scope == "dev":
        moments = {
            p.name: trial_moments(np.asarray(grid["daily_sharpes"][p.name])) for p in periods
        }
        # The test DSR reuses the train-period trial dispersion: the grid is never
        # evaluated on the test set.
        block["grid"]["trial_moments"] = {k: list(v) for k, v in moments.items()}
    else:
        n, var = (trials or {}).get(name, (0, None))
        moments = {p.name: (n, var) for p in periods}
    for p in periods:
        main_res = ev.run(full_entries, rules, p.start_ms, p.end_ms)
        block["periods"][p.name]["deflated_sharpe"] = deflated_sharpe(
            daily_returns(main_res), *moments[p.name]
        )
    block["walk_forward"] = _walk_forward(ev, name, rules, grid, scope)
    return block


def _cost_grid(
    ev: Evaluator, entries: np.ndarray, rules: ExitRulesConfig, p: BacktestPeriod
) -> list[dict[str, Any]]:
    rows = []
    for f, s in itertools.product(ev.bt.fee_multipliers, ev.bt.slippage_multipliers):
        costs = FillCosts.from_config(ev.cfg.costs, f, s)
        res = ev.run(entries, rules, p.start_ms, p.end_ms, costs=costs)
        st = ev.stats(res, uncertainty=False)
        rows.append(
            {
                "fee_mult": f,
                "slippage_mult": s,
                "round_trip_market_bps": costs.market_buy.total_bps + costs.market_sell.total_bps,
                "trades": st["trade"].get("trades", 0),
                "mean_net_bps": st["trade"].get("mean_net_bps"),
                "profit_factor": st["trade"].get("profit_factor"),
                "net_return": st["portfolio"].get("net_return"),
                "sharpe": st["portfolio"].get("sharpe"),
            }
        )
    return rows


def _random_null(
    ev: Evaluator,
    sig: pd.DataFrame,
    rules: ExitRulesConfig,
    p: BacktestPeriod,
    main: BacktestResult,
) -> dict[str, Any]:
    k = len(main.trades)
    if k == 0:
        return {"simulations": 0}
    s, e = ev._bounds(p.start_ms, p.end_ms)
    i0, i1 = ev.prep.arrays.index_range(s, e)
    elig = np.flatnonzero(random_eligible(sig)[i0 : i1 - 1]) + i0
    if len(elig) < k:
        return {"simulations": 0, "eligible_bars": len(elig)}
    rng = np.random.default_rng(ev.bt.seed)
    n = len(ev.prep.arrays)
    means = []
    counts = []
    for _ in range(ev.bt.random_null_simulations):
        mask = np.zeros(n, dtype=bool)
        mask[rng.choice(elig, size=k, replace=False)] = True
        res = ev.run(mask, rules, s, e, sized=False)
        if len(res.trades):
            means.append(res.trades["net_ret"].mean() * 1e4)
            counts.append(len(res.trades))
    arr = np.asarray(means)
    obs = float(main.trades["net_ret"].mean() * 1e4)
    return {
        "simulations": len(arr),
        "eligible_bars": len(elig),
        "strategy_mean_net_bps": obs,
        "null_mean_net_bps": float(arr.mean()),
        "null_ci95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))],
        "null_mean_trades": float(np.mean(counts)),
        "p_null_ge_strategy": float((np.sum(arr >= obs) + 1) / (len(arr) + 1)),
    }


# --------------------------------------------------------------------------- grid


def _grid(
    ev: Evaluator,
    name: str,
    rules: ExitRulesConfig,
    *,
    periods: list[BacktestPeriod],
    scope: str,
    say: Progress,
) -> dict[str, Any]:
    """Every grid configuration on every period, plus one continuous trade-only run per
    configuration used by the walk-forward selection."""
    bt = ev.bt
    grid = bt.grids[name]
    keys = list(grid)
    base = ev.prep.strategies[name]
    sig_keys = [k for k in keys if k in type(base.params).model_fields]
    exit_keys = [k for k in keys if k in ExitRulesConfig.model_fields]
    unknown = set(keys) - set(sig_keys) - set(exit_keys)
    if unknown:
        raise ValueError(f"grid keys {sorted(unknown)} are neither strategy nor exit parameters")
    first = bt.periods[0].start_ms
    cont_end = bt.period(bt.sealed_period).start_ms if scope == "dev" else ev.prep.data_end_ms
    rows: list[dict[str, Any]] = []
    continuous: list[tuple[dict[str, Any], pd.DataFrame]] = []
    daily_sharpes: dict[str, list[float]] = {p.name: [] for p in periods}
    default = {k: getattr(base.params, k) for k in sig_keys} | {
        k: getattr(rules, k) for k in exit_keys
    }
    combos = list(itertools.product(*(grid[k] for k in sig_keys)))
    for n_sig, sig_vals in enumerate(combos):
        sp = dict(zip(sig_keys, sig_vals, strict=True))
        strat = _strategy_with(base, sp)
        entries = strat.evaluate(ev.prep.frame)["long_signal"].to_numpy(dtype=bool)
        for exit_vals in itertools.product(*(grid[k] for k in exit_keys)):
            ep = dict(zip(exit_keys, exit_vals, strict=True))
            r = _rules_with(rules, ep)
            params = sp | ep
            row: dict[str, Any] = {"params": params, "is_default": params == default}
            if scope == "dev":
                for p in periods:
                    res = ev.run(entries, r, p.start_ms, p.end_ms)
                    lt = _light(res.trades)
                    sr = sharpe_daily(daily_returns(res))
                    row[p.name] = lt | {"daily_sharpe": sr}
                    if sr is not None:
                        daily_sharpes[p.name].append(sr)
            cont = ev.run(entries, r, first, cont_end, sized=False)
            continuous.append((params, cont.trades[["entry_time_ms", "exit_time_ms", "net_ret"]]))
            rows.append(row)
        say(f"{name} grid: {n_sig + 1}/{len(combos)} signal settings")
    summary = _grid_summary(rows, periods, keys) if scope == "dev" else {"configs": len(rows)}
    return {
        "summary": summary,
        "continuous": continuous,
        "default": default,
        "daily_sharpes": daily_sharpes if scope == "dev" else {},
    }


def _grid_summary(
    rows: list[dict[str, Any]], periods: list[BacktestPeriod], keys: list[str]
) -> dict[str, Any]:
    out: dict[str, Any] = {"configs": len(rows), "periods": {}}
    for p in periods:
        vals = np.array(
            [
                r[p.name]["mean_net_bps"] if r[p.name]["mean_net_bps"] is not None else np.nan
                for r in rows
            ]
        )
        trades = np.array([r[p.name]["trades"] for r in rows])
        ok = np.isfinite(vals)
        marginals: dict[str, Any] = {}
        for k in keys:
            levels: dict[str, Any] = {}
            for lvl in sorted({r["params"][k] for r in rows}):
                sel = np.array([r["params"][k] == lvl for r in rows]) & ok
                levels[str(lvl)] = {
                    "median_mean_net_bps": float(np.median(vals[sel])) if sel.any() else None,
                    "share_positive": float((vals[sel] > 0).mean()) if sel.any() else None,
                }
            marginals[k] = levels
        out["periods"][p.name] = {
            "configs_with_trades": int(ok.sum()),
            "share_positive": float((vals[ok] > 0).mean()) if ok.any() else None,
            "median_mean_net_bps": float(np.median(vals[ok])) if ok.any() else None,
            "best_mean_net_bps": float(np.max(vals[ok])) if ok.any() else None,
            "worst_mean_net_bps": float(np.min(vals[ok])) if ok.any() else None,
            "median_trades": float(np.median(trades)),
            "marginals": marginals,
        }
    if len(periods) >= 2:
        a, b = periods[0].name, periods[1].name
        pairs = [
            (r[a]["mean_net_bps"], r[b]["mean_net_bps"])
            for r in rows
            if r[a]["trades"] >= 20 and r[b]["trades"] >= 20
        ]
        if len(pairs) >= 10:
            x, y = np.array(pairs).T
            rank = pd.Series(x).rank().corr(pd.Series(y).rank())
            best = max(range(len(pairs)), key=lambda i: pairs[i][0])
            out["rank_corr_train_validation"] = float(rank)
            out["rank_corr_pairs"] = len(pairs)
            out["share_positive_in_both"] = float(np.mean((x > 0) & (y > 0)))
            out["best_train_config_validation_bps"] = float(pairs[best][1])
            out["best_train_config_train_bps"] = float(pairs[best][0])
        top = max(
            (r for r in rows if r[a]["trades"] >= 20 and r[a]["mean_net_bps"] is not None),
            key=lambda r: r[a]["mean_net_bps"],
            default=None,
        )
        if top is not None:
            out["best_train_config"] = {"params": top["params"], a: top[a], b: top[b]}
        dflt = next((r for r in rows if r["is_default"]), None)
        if dflt is not None:
            out["default_config"] = {"params": dflt["params"], a: dflt[a], b: dflt[b]}
    return out


# --------------------------------------------------------------------------- walk-forward


def _fold_starts(ev: Evaluator, scope: str) -> list[tuple[int, int]]:
    bt = ev.bt
    sealed = bt.period(bt.sealed_period)
    lo = sealed.start_ms if scope == "test" else 0
    hi = ev.prep.data_end_ms if scope == "test" else sealed.start_ms
    folds = []
    start = int(
        datetime.fromisoformat(bt.walk_forward_first_fold).replace(tzinfo=UTC).timestamp() * 1000
    )
    while start < hi:
        end = min(_add_months(start, bt.walk_forward_fold_months), hi)
        if start >= lo:
            folds.append((start, end))
        start = end
    return folds


def _walk_forward(
    ev: Evaluator, name: str, rules: ExitRulesConfig, grid: dict[str, Any], scope: str
) -> dict[str, Any]:
    bt = ev.bt
    base = ev.prep.strategies[name]
    default_entries = ev.prep.signals[name]["long_signal"].to_numpy(dtype=bool)
    folds = []
    wf_trades = []
    default_trades = []
    cache: dict[str, np.ndarray] = {}
    for start, end in _fold_starts(ev, scope):
        best: tuple[float, dict[str, Any]] | None = None
        for params, trades in grid["continuous"]:
            past = trades[trades["exit_time_ms"] < start]
            if len(past) < bt.walk_forward_min_trades:
                continue
            m = float(past["net_ret"].mean())
            if best is None or m > best[0] or (m == best[0] and params == grid["default"]):
                best = (m, params)
        fold: dict[str, Any] = {"start": _ms_iso(start), "end": _ms_iso(end)}
        if best is None or best[0] <= 0:
            fold["selected"] = None
            fold["decision"] = "NO_TRADE"
            fold["selected_train_mean_bps"] = best[0] * 1e4 if best else None
            fold["wf"] = {"trades": 0, "net_return": 0.0}
        else:
            params = best[1]
            key = repr(sorted(params.items()))
            if key not in cache:
                cache[key] = (
                    _strategy_with(base, params)
                    .evaluate(ev.prep.frame)["long_signal"]
                    .to_numpy(dtype=bool)
                )
            res = ev.run(cache[key], _rules_with(rules, params), start, end)
            st = ev.stats(res, uncertainty=False)
            fold["selected"] = params
            fold["decision"] = "TRADE"
            fold["selected_train_mean_bps"] = best[0] * 1e4
            fold["wf"] = {
                **_light(res.trades),
                "net_return": st["portfolio"].get("net_return", 0.0),
            }
            wf_trades.append(res.trades)
        dres = ev.run(default_entries, rules, start, end)
        dst = ev.stats(dres, uncertainty=False)
        fold["default"] = {
            **_light(dres.trades),
            "net_return": dst["portfolio"].get("net_return", 0.0),
        }
        default_trades.append(dres.trades)
        folds.append(fold)

    def combined(parts: list[pd.DataFrame], key: str) -> dict[str, Any]:
        parts = [p for p in parts if len(p)]
        trades = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        st = (
            trade_stats(
                trades, gap_bars=bt.episode_gap_bars, samples=bt.bootstrap_samples, seed=bt.seed
            )
            if len(trades)
            else {"trades": 0}
        )
        compounded = float(np.prod([1 + f[key]["net_return"] for f in folds]) - 1) if folds else 0.0
        return {"trade": st, "compounded_return": compounded}

    return {
        "folds": folds,
        "walk_forward": combined(wf_trades, "wf"),
        "default": combined(default_trades, "default"),
        "selection_rule": "best mean net trade return on all earlier data, "
        f">= {bt.walk_forward_min_trades} closed trades, NO_TRADE if not positive",
    }
