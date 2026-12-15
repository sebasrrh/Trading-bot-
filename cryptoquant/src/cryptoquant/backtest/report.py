"""Markdown report from the dev and test study JSON, including the pre-registered
decision rule (docs/BACKTEST_PROTOCOL.md section 8), applied mechanically."""

from __future__ import annotations

from typing import Any

from cryptoquant.backtest.variants import MEAN_REVERSION, TREND

STRESS = (1.5, 2.0)  # fee x, slippage x for decision criterion 3
NAMES = {
    TREND: "Trend following (multi-timeframe momentum + order flow)",
    MEAN_REVERSION: "Mean reversion",
}


def _f(x: Any, nd: int = 1, pct: bool = False) -> str:
    if x is None:
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, int):
        return str(x)
    return f"{x * 100:.{nd}f}%" if pct else f"{x:.{nd}f}"


def _ci(ci: list[float] | None, nd: int = 1) -> str:
    return f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]" if ci else "-"


def _table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


# --------------------------------------------------------------------------- decision


def decide(name: str, dev: dict[str, Any], test: dict[str, Any] | None) -> dict[str, Any]:
    """Apply the decision rule. Without test results only the dev criteria are shown."""
    d = dev["strategies"][name]
    train = d["periods"]["train"]["main"]["trade"].get("mean_net_bps")
    val = d["periods"]["validation"]["main"]["trade"].get("mean_net_bps")
    crit: dict[str, Any] = {
        "4_train_and_validation_positive": bool(train and val and train > 0 and val > 0),
    }
    if test is None:
        return {"criteria": crit, "verdict": "PENDING (test set not evaluated)"}
    t = test["strategies"][name]
    tp = t["periods"]["test"]
    tt = tp["main"]["trade"]
    m = tt.get("mean_net_bps")
    stress_row: dict[str, Any] = next(
        (r for r in tp["costs"] if (r["fee_mult"], r["slippage_mult"]) == STRESS), {}
    )
    stress = stress_row.get("mean_net_bps")
    wf_dev = d["walk_forward"]["walk_forward"]["trade"]
    wf_test = t["walk_forward"]["walk_forward"]["trade"]
    n = (wf_dev.get("trades") or 0) + (wf_test.get("trades") or 0)
    wf_mean = (
        (
            (wf_dev.get("trades") or 0) * (wf_dev.get("mean_net_bps") or 0)
            + (wf_test.get("trades") or 0) * (wf_test.get("mean_net_bps") or 0)
        )
        / n
        if n
        else None
    )
    crit |= {
        "1_test_mean_positive_p_lt_0.05": bool(
            m is not None and m > 0 and (tt.get("p_mean_le_0") or 1) < 0.05
        ),
        "2_test_episodes_ge_30": (tt.get("episodes") or 0) >= 30,
        "3_test_positive_at_fee1.5_slip2": bool(stress is not None and stress > 0),
        "5_beats_random_entry_p_lt_0.05": (tp["random_null"].get("p_null_ge_strategy") or 1) < 0.05,
        "6_walk_forward_oos_positive": bool(wf_mean is not None and wf_mean > 0),
    }
    if m is None or m <= 0:  # also covers "<= 0 in both validation and test"
        verdict = "REJECT"
    elif all(crit.values()):
        verdict = "ADVANCE"
    else:
        verdict = "INCONCLUSIVE"
    return {
        "criteria": crit,
        "verdict": verdict,
        "test_mean_net_bps": m,
        "walk_forward_oos_mean_net_bps": wf_mean,
        "walk_forward_oos_trades": n,
    }


# --------------------------------------------------------------------------- sections


def _period_blocks(name: str, dev: dict[str, Any], test: dict[str, Any] | None) -> dict[str, Any]:
    out = dict(dev["strategies"][name]["periods"])
    if test is not None:
        out.update(test["strategies"][name]["periods"])
    return out


def _main_table(periods: dict[str, Any]) -> str:
    rows = []
    for p, pb in periods.items():
        t, q = pb["main"]["trade"], pb["main"]["portfolio"]
        dsr = pb.get("deflated_sharpe", {})
        rows.append(
            [
                p,
                _f(t.get("trades")),
                _f(t.get("episodes")),
                _f(t.get("mean_gross_bps")),
                _f(t.get("mean_net_bps")),
                _ci(t.get("bootstrap_mean_bps_ci95")),
                _f(t.get("p_mean_le_0"), 3),
                _f(t.get("win_rate"), 1, True),
                _f(t.get("avg_win_bps")),
                _f(t.get("avg_loss_bps")),
                _f(t.get("profit_factor"), 2),
                _f(q.get("net_return"), 1, True),
                _f(q.get("cagr"), 1, True),
                _f(q.get("max_drawdown"), 1, True),
                _f(q.get("sharpe"), 2),
                _ci(q.get("sharpe_ci95"), 2),
                _f(q.get("sortino"), 2),
                _f(q.get("psr_vs_0"), 3),
                _f(dsr.get("dsr"), 3),
                _f(q.get("exposure"), 2, True),
                _f(q.get("turnover_per_year"), 0),
                q.get("first_10pct_drawdown") or "-",
            ]
        )
    return _table(
        [
            "period",
            "trades",
            "episodes",
            "gross bps/trade",
            "net bps/trade",
            "net 95% CI",
            "p(mean≤0)",
            "win rate",
            "avg win bps",
            "avg loss bps",
            "profit factor",
            "net return",
            "CAGR",
            "max DD",
            "Sharpe",
            "Sharpe 95% CI",
            "Sortino",
            "PSR",
            "DSR",
            "exposure",
            "turnover/yr",
            "10% DD hit",
        ],
        rows,
    )


def _variants_table(periods: dict[str, Any]) -> str:
    keys = list(next(iter(periods.values()))["variants"])
    rows = []
    for k in keys:
        first = next(iter(periods.values()))["variants"][k]
        row = [k + (" (research)" if first["research_only"] else ""), first["description"]]
        for pb in periods.values():
            t = pb["variants"][k]["trade"]
            row.append(
                f"{_f(t.get('mean_net_bps'))} {_ci(t.get('bootstrap_mean_bps_ci95'), 0)} "
                f"n={t.get('trades', 0)}/{t.get('episodes', 0)}"
            )
        rows.append(row)
    return _table(
        ["variant", "description", *[f"{p}: net bps [CI] n=trades/episodes" for p in periods]], rows
    )


def _costs_table(periods: dict[str, Any]) -> str:
    rows = []
    first = next(iter(periods.values()))["costs"]
    for i, r in enumerate(first):
        row = [_f(r["fee_mult"]), _f(r["slippage_mult"]), _f(r["round_trip_market_bps"])]
        for pb in periods.values():
            c = pb["costs"][i]
            row.append(f"{_f(c['mean_net_bps'])} / {_f(c['net_return'], 1, True)}")
        rows.append(row)
    return _table(
        [
            "fee x",
            "slippage x",
            "market round trip bps",
            *[f"{p}: net bps/trade / net return" for p in periods],
        ],
        rows,
    )


def _regime_table(periods: dict[str, Any], btc: dict[str, Any]) -> str:
    regimes = sorted(
        {
            r
            for pb in periods.values()
            for r in pb["variants"][next(k for k in pb["variants"] if k.endswith("any_regime"))][
                "by_regime"
            ]
        }
        | {r for b in btc.values() for r in b}
    )
    rows = []
    for reg in regimes:
        row = [reg]
        for p, pb in periods.items():
            main = pb["by_regime"].get(reg)
            anyk = next(k for k in pb["variants"] if k.endswith("any_regime"))
            anyr = pb["variants"][anyk]["by_regime"].get(reg)
            b = btc.get(p, {}).get(reg)
            row.append(
                (f"{main['trades']} @ {_f(main['mean_net_bps'])}" if main else "-")
                + " | "
                + (f"{anyr['trades']} @ {_f(anyr['mean_net_bps'])}" if anyr else "-")
                + " | "
                + (
                    f"{_f(b['share_of_time'], 0, True)}, {_f(b['mean_daily_log_return'] * 1e4, 0)}"
                    if b
                    else "-"
                )
            )
        rows.append(row)
    return _table(
        [
            "regime",
            *[f"{p}: strategy n@bps · no-filter n@bps · BTC time, bps/day" for p in periods],
        ],
        rows,
    )


def _wf_table(dev_wf: dict[str, Any], test_wf: dict[str, Any] | None) -> str:
    folds = list(dev_wf["folds"]) + (list(test_wf["folds"]) if test_wf else [])
    rows = []
    for f in folds:
        sel = f["selected"]
        rows.append(
            [
                f["start"],
                f["end"],
                f["decision"],
                ", ".join(f"{k}={v:g}" for k, v in sel.items()) if sel else "-",
                _f(f["selected_train_mean_bps"]),
                f"{f['wf']['trades']} @ {_f(f['wf'].get('mean_net_bps'))}",
                _f(f["wf"]["net_return"], 1, True),
                f"{f['default']['trades']} @ {_f(f['default'].get('mean_net_bps'))}",
                _f(f["default"]["net_return"], 1, True),
            ]
        )
    return _table(
        [
            "fold start",
            "end",
            "WF decision",
            "selected parameters",
            "in-sample bps",
            "WF trades @ bps",
            "WF return",
            "default trades @ bps",
            "default return",
        ],
        rows,
    )


def _wf_totals(label: str, wf: dict[str, Any]) -> list[str]:
    out = []
    for key in ("walk_forward", "default"):
        t = wf[key]["trade"]
        out.append(
            f"* {label}, {key.replace('_', '-')}: {t.get('trades', 0)} trades / "
            f"{t.get('episodes', 0)} episodes, mean {_f(t.get('mean_net_bps'))} bps "
            f"(95% CI {_ci(t.get('bootstrap_mean_bps_ci95'))}, p(mean≤0) "
            f"{_f(t.get('p_mean_le_0'), 3)}), "
            f"compounded {_f(wf[key]['compounded_return'], 1, True)}"
        )
    return out


def _grid_section(g: dict[str, Any]) -> list[str]:
    lines = [f"{g['configs']} configurations, each run on train and validation.", ""]
    rows = []
    for p, gp in g["periods"].items():
        rows.append(
            [
                p,
                _f(gp["share_positive"], 1, True),
                _f(gp["median_mean_net_bps"]),
                _f(gp["best_mean_net_bps"]),
                _f(gp["worst_mean_net_bps"]),
                _f(gp["median_trades"], 0),
            ]
        )
    lines.append(
        _table(
            ["period", "configs with net > 0", "median net bps", "best", "worst", "median trades"],
            rows,
        )
    )
    lines.append("")
    lines.append(
        f"Rank correlation of configuration performance, train vs validation: "
        f"**{_f(g.get('rank_corr_train_validation'), 2)}** over {g.get('rank_corr_pairs')} "
        f"configurations; share positive in both: {_f(g.get('share_positive_in_both'), 1, True)}."
    )
    b = g.get("best_train_config")
    if b:
        lines.append(
            f"Best train configuration {b['params']}: train {_f(b['train']['mean_net_bps'])} bps "
            f"({b['train']['trades']} trades) → validation "
            f"{_f(b['validation']['mean_net_bps'])} bps ({b['validation']['trades']} trades)."
        )
    lines.append("")
    keys = list(next(iter(g["periods"].values()))["marginals"])
    rows = []
    for k in keys:
        for lvl in next(iter(g["periods"].values()))["marginals"][k]:
            row = [k, lvl]
            for gp in g["periods"].values():
                m = gp["marginals"][k][lvl]
                row.append(f"{_f(m['median_mean_net_bps'])} ({_f(m['share_positive'], 0, True)})")
            rows.append(row)
    lines.append("Marginal effect (median net bps across all other settings, share positive):")
    lines.append("")
    lines.append(_table(["parameter", "value", *list(g["periods"])], rows))
    return lines


def _benchmarks(dev: dict[str, Any], test: dict[str, Any] | None) -> str:
    bench = dict(dev["benchmarks"])
    if test:
        bench.update(test["benchmarks"])
    rows = []
    for p, b in bench.items():
        for k, v in b.items():
            rows.append(
                [
                    p,
                    k,
                    _f(v.get("trades")),
                    _f(v.get("net_return"), 1, True),
                    _f(v.get("cagr"), 1, True),
                    _f(v.get("max_drawdown"), 1, True),
                    _f(v.get("sharpe"), 2),
                    _ci(v.get("sharpe_ci95"), 2),
                    _f(v.get("exposure"), 0, True),
                ]
            )
    return _table(
        [
            "period",
            "benchmark",
            "trades",
            "net return",
            "CAGR",
            "max DD",
            "Sharpe",
            "Sharpe 95% CI",
            "exposure",
        ],
        rows,
    )


def render(dev: dict[str, Any], test: dict[str, Any] | None) -> str:
    lines: list[str] = ["# Phase 5 backtest results", ""]
    lines.append(
        "Generated by `cryptoquant backtest-report` from `phase5_dev.json`"
        + (" and `phase5_test.json`" if test else "")
        + ". Method: `docs/BACKTEST_PROTOCOL.md` (pre-registered). All figures are net of "
        "modelled costs unless labelled gross. bps = basis points of trade notional."
    )
    lines += ["", "## Verdict (pre-registered decision rule)", ""]
    rows = []
    for name in dev["strategies"]:
        dcs = decide(name, dev, test)
        crit = ", ".join(f"{k}: {'pass' if v else 'FAIL'}" for k, v in dcs["criteria"].items())
        rows.append([NAMES.get(name, name), f"**{dcs['verdict']}**", crit])
    lines.append(_table(["strategy", "verdict", "criteria"], rows))
    lines += ["", "## Setup", ""]
    lines.append(
        f"* Data: Binance BTC/USDT, first bar {dev['data']['first_bar']}; "
        + (
            f"test data to {test['data']['data_end']}."
            if test
            else f"dev data cut at {dev['data']['data_end']} (the sealed period is not loaded)."
        )
    )
    per = dict(dev["periods"]) | (test["periods"] if test else {})
    lines.append(
        "* Periods: " + "; ".join(f"{k} {v['start']} → {v['end']}" for k, v in per.items())
    )
    mk, lm = dev["costs"]["market_side"], dev["costs"]["limit_side"]
    lines.append(
        "* Costs per fill (bps): market "
        + ", ".join(f"{k} {v['bps']:g} ({v['basis']})" for k, v in mk["components"].items())
        + f" = {mk['total_bps']:g}; resting take-profit limit = {lm['total_bps']:g} (fee only)."
    )
    sz = dev["sizing"]
    lines.append(
        f"* Sizing: start {sz['initial_equity_quote']:.2f} USDT (500 MXN at the configured "
        f"rate), {sz['risk_per_trade_pct']}% risk per trade at the stop, max "
        f"{sz['max_exposure_pct']:g}% of equity, 0.00001 BTC step, 5 USDT minimum."
    )
    acc = (test or dev).get("holdout_access", [])
    lines.append(
        f"* Test-set ledger (`holdout_access`): {len(acc)} access(es)"
        + (": " + "; ".join(a["at"] for a in acc) if acc else "")
        + "."
    )
    lines += ["", "## Benchmarks", "", _benchmarks(dev, test), ""]
    for name in dev["strategies"]:
        d = dev["strategies"][name]
        t = test["strategies"][name] if test else None
        periods = _period_blocks(name, dev, test)
        lines += [
            f"## {NAMES.get(name, name)}",
            "",
            f"`{d['strategy_id']}`, exits {d['exit_rules']}",
            "",
            "### Results by period",
            "",
            _main_table(periods),
            "",
        ]
        lines += [
            "### Ablations and simple baselines (same exits)",
            "",
            _variants_table(periods),
            "",
        ]
        lines += ["### Random-entry null (same regime filter, exits and number of entries)", ""]
        rows = []
        for p, pb in periods.items():
            r = pb["random_null"]
            rows.append(
                [
                    p,
                    _f(r.get("strategy_mean_net_bps")),
                    _f(r.get("null_mean_net_bps")),
                    _ci(r.get("null_ci95")),
                    _f(r.get("p_null_ge_strategy"), 3),
                    _f(r.get("simulations")),
                ]
            )
        lines += [
            _table(
                [
                    "period",
                    "strategy bps",
                    "null mean bps",
                    "null 95% range",
                    "p(null ≥ strategy)",
                    "simulations",
                ],
                rows,
            ),
            "",
        ]
        lines += ["### Cost sensitivity", "", _costs_table(periods), ""]
        btc = dict(dev["btc_by_regime"]) | (test["btc_by_regime"] if test else {})
        lines += [
            "### By market regime (4h regime at the signal bar)",
            "",
            _regime_table(periods, btc),
            "",
        ]
        lines += ["### By year", ""]
        rows = []
        for p, pb in periods.items():
            for y, v in pb["by_year"].items():
                rows.append(
                    [p, y, _f(v["trades"]), _f(v["mean_net_bps"]), _f(v["win_rate"], 0, True)]
                )
        lines += [_table(["period", "year", "trades", "net bps", "win rate"], rows), ""]
        lines += [
            "### Parameter robustness (train and validation only)",
            "",
            *_grid_section(d["grid"]),
            "",
        ]
        lines += [
            "### Walk-forward",
            "",
            d["walk_forward"]["selection_rule"] + ".",
            "",
            _wf_table(d["walk_forward"], t["walk_forward"] if t else None),
            "",
        ]
        lines += _wf_totals("dev folds", d["walk_forward"])
        if t:
            lines += _wf_totals("test folds", t["walk_forward"])
        lines.append("")
    return "\n".join(lines) + "\n"
