"""Forward-validation report (protocol docs/FORWARD_PROTOCOL.md sections 5-8).

Everything here is computed from the forward ledger only: candles with
``provenance=forward``, decisions, fills and runs recorded after the freeze. No
historical backtest number enters any forward statistic; Phase 5 figures appear only
in a separately labelled reference line.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from cryptoquant.backtest.engine import (
    TRADE_COLUMNS,
    BacktestResult,
    FillCosts,
    MarketArrays,
    Sizing,
    _equity_curve,
    simulate_state,
)
from cryptoquant.backtest.metrics import equity_stats, trade_stats
from cryptoquant.config import AppConfig
from cryptoquant.forward.frozen import H4, M15, ema_state, initial_equity, state_on_15m
from cryptoquant.forward.ledger import Ledger, ledger_frame

WEEK_MS = 7 * 86_400_000


def _iso(ms: int | None) -> str:
    if ms is None:
        return "-"
    return pd.to_datetime(int(ms), unit="ms", utc=True).strftime("%Y-%m-%d %H:%M UTC")


def _arrays(m15: pd.DataFrame) -> MarketArrays:
    f = m15.copy()
    f["atr"] = np.nan
    f["bb_mid"] = np.nan
    return MarketArrays.from_frame(f)


def _sizing(cfg: AppConfig) -> Sizing:
    return Sizing(
        initial_equity(cfg),
        cfg.risk.risk_per_trade_pct,
        cfg.risk.max_exposure_pct,
        cfg.backtest.qty_step,
        cfg.backtest.min_notional_quote,
    )


def _flat(m: MarketArrays, start: int, end: int, eq0: float) -> BacktestResult:
    i0, i1 = m.index_range(start, end)
    return BacktestResult(
        pd.DataFrame(columns=list(TRADE_COLUMNS)),
        _equity_curve(m, (i0, i1), [], initial=eq0, sized=True),
        start,
        end,
        eq0,
    )


# --------------------------------------------------------------------------- paper ledger
def paper_result(
    cfg: AppConfig, m: MarketArrays, fills: list[dict[str, Any]], start: int, end: int
) -> BacktestResult:
    """Paper account as a BacktestResult: equity marked at each 15m close from the
    recorded fills; an open position is marked at the last close (reason open_mark)."""
    eq0 = initial_equity(cfg)
    i0, i1 = m.index_range(start, end)
    done = [f for f in fills if f["status"] == "filled"]
    close_t = m.time_ms + M15.ms
    spans: list[tuple[int, int, float, float, float]] = []
    rows: list[tuple[object, ...]] = []
    cash = eq0
    k = 0
    while k < len(done):
        en = done[k]
        ex = done[k + 1] if k + 1 < len(done) else None
        e = int(np.searchsorted(close_t, en["executed_at_ms"], side="left"))
        e = max(e, i0)
        if ex is not None:
            x = int(np.searchsorted(close_t, ex["executed_at_ms"], side="left"))
            proceeds, exit_px, reason = ex["quote_total"], ex["fill_price"], "state_off"
            exit_ref = ex["book_mid"] or ex["fill_price"]
            if ex.get("forced_by"):
                reason = str(ex["forced_by"])
        else:
            x = i1
            exit_ref = float(m.close[i1 - 1])
            exit_px = exit_ref * (1 - cfg.costs.latency_slippage_bps / 1e4)
            proceeds = en["qty"] * exit_px * (1 - cfg.costs.taker_fee_bps / 1e4)
            reason = "open_mark"
        x = min(max(x, e), i1)
        cost_in = en["quote_total"]
        spans.append((e, min(x, i1), en["qty"], cash - cost_in, cash - cost_in + proceeds))
        entry_ref = en["book_mid"] or en["fill_price"]
        gross = exit_ref / entry_ref - 1
        net = proceeds / cost_in - 1
        rows.append(
            (
                e - 1,
                e,
                min(x, i1 - 1),
                en["executed_at_ms"],
                ex["executed_at_ms"] if ex else int(m.time_ms[i1 - 1]),
                entry_ref,
                en["fill_price"],
                exit_ref,
                exit_px,
                np.nan,
                np.nan,
                reason,
                False,
                max(min(x, i1) - e, 0),
                gross,
                net,
                (gross - net) * 1e4,
                "",
                en["qty"],
                en["gross_quote"],
                proceeds - cost_in,
            )
        )
        cash = cash - cost_in + proceeds
        k += 2
    trades = pd.DataFrame(rows, columns=list(TRADE_COLUMNS))
    eq = _equity_curve(m, (i0, i1), spans, initial=eq0, sized=True)
    return BacktestResult(trades, eq, start, end, eq0)


# --------------------------------------------------------------------------- build
def build(cfg: AppConfig, ledger: Ledger, now_ms: int) -> dict[str, Any]:
    freeze = ledger.read_json("freeze.json")
    if freeze is None:
        raise FileNotFoundError("no freeze.json: run forward-freeze first")
    fstart = int(freeze["forward_start_ms"])
    h4_all = ledger_frame(ledger, H4)
    m15 = ledger_frame(ledger, M15, "forward")
    decisions = ledger.read_jsonl("decisions.jsonl")
    fills = ledger.read_jsonl("fills.jsonl")
    runs = [r for r in ledger.read_jsonl("runs.jsonl") if r.get("status") == "ok"]
    events = ledger.read_jsonl("events.jsonl")
    out: dict[str, Any] = {
        "generated_at_ms": now_ms,
        "freeze": {
            k: freeze[k]
            for k in (
                "strategy",
                "strategy_version",
                "git_commit",
                "fingerprint",
                "frozen_at_ms",
                "forward_start_ms",
            )
        },
        "decisions": _decision_summary(decisions),
        "monitoring": _monitoring(cfg, runs, events, decisions),
    }
    if m15.empty:
        out["status"] = "no forward data yet"
        out["weeks_observed"] = 0.0
        return out
    m = _arrays(m15)
    end = int(m.time_ms[-1]) + M15.ms
    out["window"] = {"start_ms": fstart, "end_ms": end, "bars_15m": len(m)}
    out["weeks_observed"] = (end - fstart) / WEEK_MS
    sizing = _sizing(cfg)
    costs = FillCosts.from_config(cfg.costs)
    st = state_on_15m(m15, ema_state(h4_all, cfg.indicators), fstart)
    results = {
        "signal_ledger": simulate_state(m, st, costs, start_ms=fstart, end_ms=end, sizing=sizing),
        "paper_ledger": paper_result(cfg, m, fills, fstart, end),
        "buy_and_hold": simulate_state(
            m, np.ones(len(m), bool), costs, start_ms=fstart, end_ms=end, sizing=sizing
        ),
        "no_trade": _flat(m, fstart, end, sizing.initial_equity),
    }
    bt = cfg.backtest
    out["results"] = {}
    for name, res in results.items():
        eq = equity_stats(
            res,
            block=bt.block_bootstrap_mean_days,
            samples=bt.block_bootstrap_samples,
            seed=bt.seed,
        )
        tr = trade_stats(
            res.trades, gap_bars=bt.episode_gap_bars, samples=bt.bootstrap_samples, seed=bt.seed
        )
        out["results"][name] = {
            "equity": eq,
            "trades": tr,
            "costs": _costs(res),
            "completed_trades": _completed(res.trades),
        }
    out["execution_accuracy"] = _accuracy(cfg, m, fills)
    out["evaluation"] = evaluate(cfg, out)
    return out


def _completed(trades: pd.DataFrame) -> int:
    if trades.empty:
        return 0
    return int((~trades["reason"].isin(["period_end", "open_mark"])).sum())


def _costs(res: BacktestResult) -> dict[str, float]:
    t = res.trades
    if t.empty:
        return {"total_quote": 0.0, "total_bps_of_initial": 0.0}
    # cost_bps is per round trip on the entry notional
    quote = float((t["cost_bps"].astype(float) / 1e4 * t["notional"].astype(float)).sum())
    return {"total_quote": quote, "total_bps_of_initial": quote / res.initial_equity * 1e4}


def _decision_summary(decisions: list[dict[str, Any]]) -> dict[str, Any]:
    acts: dict[str, int] = {}
    for d in decisions:
        acts[d["action"]] = acts.get(d["action"], 0) + 1
    return {
        "count": len(decisions),
        "by_action": acts,
        "latest": decisions[-1] if decisions else None,
    }


def _monitoring(
    cfg: AppConfig,
    runs: list[dict[str, Any]],
    events: list[dict[str, Any]],
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    delay = cfg.forward.max_execution_delay_minutes * 60_000
    run_t = np.array(sorted(r["run_at_ms"] for r in runs), dtype=np.int64)
    covered = 0
    for d in decisions:
        t = int(d["decision_at_ms"])
        j = int(np.searchsorted(run_t, t, side="left"))
        if j < len(run_t) and run_t[j] - t <= delay:
            covered += 1
    obs = [r["paper"]["observation"] for r in runs if "paper" in r]
    streams = [o["stream"] for o in obs if o.get("stream")]
    ev_types: dict[str, int] = {}
    for e in events:
        ev_types[e["type"]] = ev_types.get(e["type"], 0) + 1
    veto: dict[str, int] = {}
    for o in obs:
        for reason in o.get("liquidity_reasons") or []:
            veto[reason] = veto.get(reason, 0) + 1
    offsets = [
        abs(r["data"]["clock"]["offset_ms"])
        for r in runs
        if (r.get("data", {}).get("clock") or {}).get("offset_ms") is not None
    ]
    return {
        "runs": len(runs),
        "decisions_with_timely_run": covered,
        "decision_coverage": covered / len(decisions) if decisions else None,
        "ws_sessions": len(streams),
        "ws_observation_errors": sum(1 for o in obs if o.get("error")),
        "ws_reconnects": sum(max(int(s["connections"]) - 1, 0) for s in streams),
        "ws_sessions_disconnected_at_check": sum(1 for s in streams if not s["connected_at_check"]),
        "ws_messages": sum(int(s["messages"]) for s in streams),
        "ws_invalid_messages": sum(int(s["invalid_messages"]) for s in streams),
        "book_gaps": sum(int(s["book_gaps_detected"]) for s in streams),
        "book_corruptions": sum(int(s["book_corruptions_detected"]) for s in streams),
        "liquidity_observations": len(obs),
        "liquidity_vetoes": sum(1 for o in obs if not o["liquidity_ok"]),
        "liquidity_veto_reasons": veto,
        "rest_rejected_rows": sum(int(r["data"]["rest_rejected_rows"]) for r in runs),
        "events": ev_types,
        "max_abs_clock_offset_ms": max(offsets) if offsets else None,
    }


def _accuracy(cfg: AppConfig, m: MarketArrays, fills: list[dict[str, Any]]) -> dict[str, Any]:
    """Observed paper fill vs the signal-ledger model fill for the same decision: the
    open of the 15m bar starting at the decision time, +/- the modelled price bps."""
    c = FillCosts.from_config(cfg.costs)
    rows = []
    for f in fills:
        if f["status"] != "filled":
            continue
        j = int(np.searchsorted(m.time_ms, int(f["decision_at_ms"]), side="left"))
        if j >= len(m) or int(m.time_ms[j]) != int(f["decision_at_ms"]):
            continue
        side = c.market_buy if f["kind"] == "entry" else c.market_sell
        bps = FillCosts.price_bps(side) / 1e4
        model = m.open[j] * (1 + bps) if f["kind"] == "entry" else m.open[j] * (1 - bps)
        sign = 1.0 if f["kind"] == "entry" else -1.0
        rows.append(
            {
                "fill_id": f["fill_id"],
                "kind": f["kind"],
                "delay_s": f["delay_ms"] / 1000,
                "model_price": float(model),
                "paper_price": f["fill_price"],
                "adverse_vs_model_bps": sign * (f["fill_price"] / model - 1) * 1e4,
                "observed_half_spread_bps": f.get("half_spread_bps"),
                "observed_impact_bps": f.get("impact_bps"),
            }
        )
    adv = [r["adverse_vs_model_bps"] for r in rows]
    rejected: dict[str, int] = {}
    for f in fills:
        if f["status"] == "rejected":
            for reason in f["reasons"]:
                key = reason.split(":")[0]
                rejected[key] = rejected.get(key, 0) + 1
    return {
        "fills": rows,
        "mean_adverse_vs_model_bps": float(np.mean(adv)) if adv else None,
        "rejected_orders": sum(1 for f in fills if f["status"] == "rejected"),
        "rejected_reasons": rejected,
    }


# --------------------------------------------------------------------------- decision rule
def evaluate(cfg: AppConfig, out: dict[str, Any]) -> dict[str, Any]:
    """Pre-registered evaluation rule (protocol section 7). Mechanical, and it can never
    return a statement of profitability: the strongest outcome is 'consistent with an
    edge', which still requires the owner's explicit approval for anything further."""
    fw = cfg.forward
    weeks = float(out.get("weeks_observed", 0.0))
    sig = out["results"]["signal_ledger"]
    eps = int(sig["trades"].get("episodes", 0))
    completed = int(sig["completed_trades"])
    independent = min(eps, completed)
    target = fw.initial_weeks
    blocks = 0 if weeks < target else 1 + int((weeks - target) // fw.extension_weeks)
    next_review = target + blocks * fw.extension_weeks if weeks >= target else target
    if weeks < target:
        verdict = "IN PROGRESS"
        why = f"{weeks:.1f} of {target} initial weeks observed"
    elif independent < fw.min_trades_preliminary:
        verdict = "INCONCLUSIVE - EXTEND"
        why = (
            f"{independent} independent completed trades < {fw.min_trades_preliminary} "
            f"(preliminary minimum); extend by {fw.extension_weeks} weeks"
        )
    elif independent < fw.min_trades_statistical:
        verdict = "PRELIMINARY - EXTEND"
        why = (
            f"{independent} trades: descriptive only, below the "
            f"{fw.min_trades_statistical}-trade statistical minimum"
        )
    else:
        ci = sig["trades"].get("bootstrap_mean_bps_ci95")
        bh = out["results"]["buy_and_hold"]["equity"].get("net_return")
        net = sig["equity"].get("net_return")
        ok = (
            ci is not None
            and ci[0] > 0
            and net is not None
            and bh is not None
            and net > bh
            and net > 0
        )
        verdict = "CONSISTENT WITH AN EDGE (NOT PROOF)" if ok else "NO EDGE DEMONSTRATED"
        why = f"CI95 of mean net/trade {ci}; net {net}; buy-and-hold {bh}"
    return {
        "verdict": verdict,
        "reason": why,
        "weeks_observed": weeks,
        "independent_completed_trades": independent,
        "next_review_week": next_review,
        "live_trading": "disabled; requires the owner's explicit approval",
    }


# --------------------------------------------------------------------------- render
def _pct(x: float | None) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x * 100:+.2f}%"


def _num(x: float | None, nd: int = 2) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def render(rep: dict[str, Any]) -> str:
    fr = rep["freeze"]
    lines = [
        "# Forward validation report - 4h EMA crossover (paper only)",
        "",
        "Generated by `cryptoquant forward-report` from the forward ledger only. "
        "Protocol: [FORWARD_PROTOCOL.md](FORWARD_PROTOCOL.md). **Nothing here is evidence "
        "of profitability.** All execution is simulated; live trading is disabled.",
        "",
        f"- Generated: {_iso(rep['generated_at_ms'])}",
        f"- Strategy: `{fr['strategy']}` {fr['strategy_version']}, commit `{fr['git_commit']}`",
        f"- Fingerprint: `{fr['fingerprint'][:16]}`, frozen {_iso(fr['frozen_at_ms'])}",
        f"- Forward data starts: {_iso(fr['forward_start_ms'])}",
        f"- Weeks observed: {rep.get('weeks_observed', 0.0):.2f}",
        "",
    ]
    if "evaluation" in rep:
        ev = rep["evaluation"]
        lines += [
            f"**Status: {ev['verdict']}** - {ev['reason']}. "
            f"Next scheduled review: week {ev['next_review_week']}.",
            "",
        ]
    else:
        lines += [f"**Status:** {rep.get('status', '-')}", ""]
    d = rep["decisions"]
    lines += [
        "## Decisions",
        "",
        f"{d['count']} closed forward 4h bars evaluated: "
        + (", ".join(f"{k} {v}" for k, v in sorted(d["by_action"].items())) or "none"),
        "",
    ]
    if d["latest"]:
        la = d["latest"]
        lines += [
            f"Latest: bar {_iso(la['bar_open_ms'])}, EMA-fast {la['ema_fast']:.2f}, "
            f"EMA-slow {la['ema_slow']:.2f}, state "
            f"{'LONG' if la['state_long'] else 'FLAT'}, action `{la['action']}`.",
            "",
        ]
    if "results" in rep:
        lines += _render_results(rep)
    lines += _render_monitoring(rep["monitoring"])
    return "\n".join(lines) + "\n"


def _render_results(rep: dict[str, Any]) -> list[str]:
    lines = [
        "## Performance over the same forward window",
        "",
        "| Series | Net return | Max DD | Sharpe | Sortino | Trades (done) | PF | "
        "Expectancy bps | Exposure | Costs (quote) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rep["results"].items():
        e, t = r["equity"], r["trades"]
        lines.append(
            f"| {name} | {_pct(e.get('net_return'))} | {_pct(e.get('max_drawdown'))} | "
            f"{_num(e.get('sharpe'))} | {_num(e.get('sortino'))} | "
            f"{t.get('trades', 0)} ({r['completed_trades']}) | "
            f"{_num(t.get('profit_factor'))} | {_num(t.get('expectancy_bps'), 1)} | "
            f"{_pct(e.get('exposure'))} | {_num(r['costs']['total_quote'], 4)} |"
        )
    lines += [
        "",
        "Sharpe and Sortino are annualised from daily returns and are meaningless over "
        "a few weeks; they are reported because the protocol requires them. "
        "Trades include an open position marked at the last close (not completed).",
        "",
    ]
    acc = rep["execution_accuracy"]
    lines += [
        "## Execution simulation accuracy",
        "",
        f"- Paper fills: {len(acc['fills'])}; rejected paper orders: "
        f"{acc['rejected_orders']} {acc['rejected_reasons'] or ''}",
        f"- Mean adverse difference, paper fill vs model fill: "
        f"{_num(acc['mean_adverse_vs_model_bps'])} bps",
        "",
    ]
    for f in acc["fills"]:
        lines.append(
            f"  - fill {f['fill_id']} {f['kind']}: delay {f['delay_s']:.0f}s, "
            f"model {f['model_price']:.2f}, paper {f['paper_price']:.2f}, "
            f"{f['adverse_vs_model_bps']:+.2f} bps"
        )
    return [*lines, ""]


def _render_monitoring(mo: dict[str, Any]) -> list[str]:
    cov = mo["decision_coverage"]
    return [
        "## Data quality and reliability",
        "",
        f"- Runs: {mo['runs']}; decisions with a run within the execution delay: "
        f"{mo['decisions_with_timely_run']} ({_pct(cov) if cov is not None else '-'})",
        f"- WebSocket sessions: {mo['ws_sessions']}, reconnects {mo['ws_reconnects']}, "
        f"disconnected at check {mo['ws_sessions_disconnected_at_check']}, observation errors "
        f"{mo['ws_observation_errors']}, messages {mo['ws_messages']}, invalid "
        f"{mo['ws_invalid_messages']}",
        f"- Order book: sequence gaps {mo['book_gaps']}, corruptions {mo['book_corruptions']}",
        f"- Liquidity gate: {mo['liquidity_vetoes']} vetoes in "
        f"{mo['liquidity_observations']} observations {mo['liquidity_veto_reasons'] or ''}",
        f"- REST rejected rows: {mo['rest_rejected_rows']}; events: {mo['events'] or 'none'}",
        f"- Max |clock offset|: {mo['max_abs_clock_offset_ms']} ms",
        "",
    ]
