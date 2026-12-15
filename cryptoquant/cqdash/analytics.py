"""Trades, equity curves and metrics.

Strategy-dependent numbers are produced ONLY by the frozen code, called exactly as the
official ``cryptoquant forward-report`` calls it:

* forward signal ledger, buy-and-hold, no-trade - ``simulate_state`` / ``_flat`` on the
  stored forward 15m candles with ``state_on_15m(ema_state(...))``;
* forward paper ledger - ``paper_result`` over the recorded fills;
* the pre-registered verdict, coverage and execution accuracy - ``report.build``;
* historical reconstruction - ``simulate_state`` with ``ema_state`` on the stored 4h
  warm-up candles (see ``historical``).

The summary statistics in ``trade_metrics`` / ``equity_metrics`` are plain arithmetic on
those trades and curves, with the definitions written next to each figure.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cryptoquant.backtest.engine import BacktestResult, FillCosts, simulate_state
from cryptoquant.config import AppConfig
from cryptoquant.forward import report as fr
from cryptoquant.forward.frozen import H4, M15, ema_state, state_on_15m
from cryptoquant.forward.ledger import Ledger, ledger_frame

OPEN_REASONS = ("period_end", "open_mark")
SEED_WEIGHT_LIMIT = 1e-3  # historical states start once the EMA-slow seed weighs < 0.1%
DAY_MS = 86_400_000


def num(v: Any) -> float | None:
    """A finite float or None (NaN/inf/None become None)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


# --------------------------------------------------------------------------- frozen runs
def frames(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stored 4h (all) and forward 15m candles, through the frozen ``ledger_frame`` (which
    rejects duplicates and disorder by raising)."""
    led = Ledger(root)
    return ledger_frame(led, H4), ledger_frame(led, M15, "forward")


def forward_results(
    cfg: AppConfig,
    h4_all: pd.DataFrame,
    m15: pd.DataFrame,
    fstart: int,
    fills: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """The four forward series, computed as ``report.build`` computes them."""
    if m15.empty:
        return None
    m = fr._arrays(m15)
    end = int(m.time_ms[-1]) + M15.ms
    sizing = fr._sizing(cfg)
    costs = FillCosts.from_config(cfg.costs)
    st = state_on_15m(m15, ema_state(h4_all, cfg.indicators), fstart)
    return {
        "start_ms": fstart,
        "end_ms": end,
        "costs": costs,
        "results": {
            "paper": fr.paper_result(cfg, m, fills, fstart, end),
            "signal": simulate_state(m, st, costs, start_ms=fstart, end_ms=end, sizing=sizing),
            "buy_hold": simulate_state(
                m, np.ones(len(m), bool), costs, start_ms=fstart, end_ms=end, sizing=sizing
            ),
            "no_trade": fr._flat(m, fstart, end, sizing.initial_equity),
        },
    }


def official_report(cfg: AppConfig, root: Path, now_ms: int) -> dict[str, Any]:
    """The frozen ``forward-report`` document itself (verdict, coverage, accuracy)."""
    return fr.build(cfg, Ledger(root), now_ms)


def seed_bars(slow: int) -> int:
    """Bars after the first EMA-slow value until its SMA seed weighs < SEED_WEIGHT_LIMIT."""
    return math.ceil(math.log(SEED_WEIGHT_LIMIT) / math.log((slow - 1) / (slow + 1)))


def historical(cfg: AppConfig, h4_all: pd.DataFrame, fstart: int) -> dict[str, Any] | None:
    """Historical reconstruction on the stored 4h WARM-UP candles (before the forward
    start). Uses the frozen ``ema_state`` and ``simulate_state`` with the frozen cost
    model. Entry/exit prices are exact: the first 15m open after a 4h close is that next
    4h bar's open. Equity is marked at 4h closes (the forward ledger marks at 15m).
    These records are in-sample warm-up data and are NOT forward evidence."""
    warm = h4_all[h4_all["open_time_ms"] < fstart].reset_index(drop=True)
    slow = cfg.indicators.ema_slow
    i0 = (slow - 1) + seed_bars(slow)
    if len(warm) < i0 + 2:
        return None
    states = ema_state(warm, cfg.indicators)
    m = fr._arrays(warm)
    start = int(warm["open_time_ms"].iloc[i0])
    costs = FillCosts.from_config(cfg.costs)
    sizing = fr._sizing(cfg)
    st = states["state"].to_numpy(dtype=bool)
    signals = []
    prev = False
    for r in states.iloc[i0:].to_dict("records"):
        cur = bool(r["state"])
        signals.append(
            {
                "bar_open_ms": int(r["open_time_ms"]),
                "decision_at_ms": int(r["close_time_ms"]),
                "close": float(r["close"]),
                "ema_fast": num(r["ema_fast"]),
                "ema_slow": num(r["ema_slow"]),
                "state_long": cur,
                "action": {
                    (False, True): "enter",
                    (True, True): "hold_long",
                    (True, False): "exit",
                    (False, False): "no_trade",
                }[(prev, cur)],
            }
        )
        prev = cur
    end = int(warm["open_time_ms"].iloc[-1]) + H4.ms
    return {
        "start_ms": start,
        "end_ms": end,
        "costs": costs,
        "seed_bars": i0,
        "signals": signals,
        "results": {
            "signal": simulate_state(m, st, costs, start_ms=start, end_ms=end, sizing=sizing),
            "buy_hold": simulate_state(
                m, np.ones(len(m), bool), costs, start_ms=start, end_ms=end, sizing=sizing
            ),
        },
    }


def price_series(h4_all: pd.DataFrame, cfg: AppConfig) -> list[dict[str, Any]]:
    """4h closes with the frozen EMA-fast/EMA-slow (NaN before enough bars -> None)."""
    if h4_all.empty:
        return []
    st = ema_state(h4_all, cfg.indicators)
    return [
        {
            "t": int(r["close_time_ms"]),
            "close": float(r["close"]),
            "ema_fast": num(r["ema_fast"]),
            "ema_slow": num(r["ema_slow"]),
            "state_long": bool(r["state"]),
        }
        for r in st.to_dict("records")
    ]


# --------------------------------------------------------------------------- trades
def model_trades(
    res: BacktestResult,
    costs: FillCosts,
    *,
    prefix: str,
    record_class: str,
    ledger: str,
    bar_ms: int,
) -> list[dict[str, Any]]:
    """Trade rows of a frozen-model result. Fees are the exchange fees implied by the
    frozen cost model; gross = net + fees (before fees, after spread/impact/latency)."""
    buy_fee = FillCosts.fee_bps(costs.market_buy) / 1e4
    sell_fee = FillCosts.fee_bps(costs.market_sell) / 1e4
    out = []
    for i, t in enumerate(res.trades.to_dict("records"), start=1):
        qty = float(t["qty"])
        cost_in = qty * float(t["entry_fill"]) * (1 + buy_fee)
        is_open = t["reason"] in OPEN_REASONS
        fee_in = qty * float(t["entry_fill"]) * buy_fee
        fee_out = qty * float(t["exit_fill"]) * sell_fee
        net = float(t["pnl"])
        row: dict[str, Any] = {
            "id": f"{prefix}-{i:04d}",
            "ledger": ledger,
            "record_class": record_class,
            "asset": "BTC/USDT",
            "timeframe": "4h",
            "direction": "LONG",
            "status": "open" if is_open else "closed",
            "entry_time_ms": int(t["entry_time_ms"]),
            "entry_price": float(t["entry_fill"]),
            "entry_ref": float(t["entry_ref"]),
            "qty": qty,
            "notional": qty * float(t["entry_fill"]),
            "cost_basis": cost_in,
            "exit_reason": str(t["reason"]),
            "bars_held": int(t["bars_held"]),
            "cost_bps_round_trip": num(t["cost_bps"]),
        }
        if is_open:
            mark_t = int(t["exit_time_ms"]) + bar_ms
            row.update(
                exit_time_ms=None,
                exit_price=None,
                fees=fee_in,
                gross_pnl=None,
                net_pnl=None,
                return_pct=None,
                holding_ms=None,
                mark_time_ms=mark_t,
                mark_price=float(t["exit_ref"]),
                unrealized_net_pnl=net,
                unrealized_return_pct=net / cost_in * 100 if cost_in else None,
            )
        else:
            row.update(
                exit_time_ms=int(t["exit_time_ms"]),
                exit_price=float(t["exit_fill"]),
                exit_ref=float(t["exit_ref"]),
                fees=fee_in + fee_out,
                gross_pnl=net + fee_in + fee_out,
                net_pnl=net,
                return_pct=net / cost_in * 100 if cost_in else None,
                holding_ms=int(t["exit_time_ms"]) - int(t["entry_time_ms"]),
            )
        out.append(row)
    return out


def paper_trades(
    fills: list[dict[str, Any]], paper: BacktestResult | None, issues: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Round trips from the recorded paper fills (entry then exit, as ``paper_result``
    pairs them). An open position takes its mark from the frozen ``paper_result`` when
    forward candles exist; otherwise it is shown without a mark."""
    done = [f for f in fills if f["status"] == "filled"]
    marks = []
    if paper is not None and not paper.trades.empty:
        marks = paper.trades.to_dict("records")
    out = []
    k = 0
    n = 0
    while k < len(done):
        en = done[k]
        if en["kind"] != "entry":
            issues.append(
                {
                    "file": "fills.jsonl",
                    "line": en.get("_line"),
                    "severity": "error",
                    "message": f"fill {en['fill_id']} is an exit with no open entry",
                }
            )
            k += 1
            continue
        ex = done[k + 1] if k + 1 < len(done) else None
        if ex is not None and ex["kind"] != "exit":
            issues.append(
                {
                    "file": "fills.jsonl",
                    "line": ex.get("_line"),
                    "severity": "error",
                    "message": f"fill {ex['fill_id']} is an entry while a position is open",
                }
            )
            ex = None
        n += 1
        row: dict[str, Any] = {
            "id": f"P-{int(en['fill_id']):04d}",
            "ledger": "paper",
            "record_class": "forward",
            "asset": "BTC/USDT",
            "timeframe": "4h",
            "direction": "LONG",
            "entry_time_ms": int(en["executed_at_ms"]),
            "entry_price": float(en["fill_price"]),
            "entry_ref": num(en.get("book_mid")),
            "qty": float(en["qty"]),
            "notional": float(en["gross_quote"]),
            "cost_basis": float(en["quote_total"]),
            "entry_fill": _fill_detail(en),
        }
        if ex is not None:
            net = float(ex["quote_total"]) - float(en["quote_total"])
            fees = float(en["fee_quote"]) + float(ex["fee_quote"])
            row.update(
                status="closed",
                exit_time_ms=int(ex["executed_at_ms"]),
                exit_price=float(ex["fill_price"]),
                exit_ref=num(ex.get("book_mid")),
                exit_reason=str(ex.get("forced_by") or "state_off"),
                fees=fees,
                gross_pnl=net + fees,
                net_pnl=net,
                return_pct=net / float(en["quote_total"]) * 100,
                holding_ms=int(ex["executed_at_ms"]) - int(en["executed_at_ms"]),
                exit_fill=_fill_detail(ex),
            )
            k += 2
        else:
            mark = (
                marks[n - 1] if len(marks) >= n and marks[n - 1]["reason"] == "open_mark" else None
            )
            row.update(
                status="open",
                exit_time_ms=None,
                exit_price=None,
                exit_reason="open",
                fees=float(en["fee_quote"]),
                gross_pnl=None,
                net_pnl=None,
                return_pct=None,
                holding_ms=None,
                mark_price=float(mark["exit_ref"]) if mark else None,
                unrealized_net_pnl=float(mark["pnl"]) if mark else None,
                unrealized_return_pct=float(mark["net_ret"]) * 100 if mark else None,
            )
            k += 1
        out.append(row)
    return out


def _fill_detail(f: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "fill_id",
        "kind",
        "decision_bar_open_ms",
        "decision_at_ms",
        "executed_at_ms",
        "delay_ms",
        "book_mid",
        "book_avg_price",
        "half_spread_bps",
        "impact_bps",
        "latency_bps",
        "fill_price",
        "qty",
        "gross_quote",
        "fee_quote",
        "quote_total",
        "forced_by",
    )
    return {k: f.get(k) for k in keys}


# --------------------------------------------------------------------------- metrics
def trade_metrics(trades: list[dict[str, Any]]) -> dict[str, Any]:
    """Closed-trade statistics. Open positions are counted but never enter a P&L figure."""
    closed = sorted((t for t in trades if t["status"] == "closed"), key=lambda t: t["exit_time_ms"])
    n_open = sum(1 for t in trades if t["status"] == "open")
    net = [float(t["net_pnl"]) for t in closed]
    rets = [float(t["return_pct"]) for t in closed]
    wins = [x for x in net if x > 0]
    losses = [x for x in net if x < 0]
    loss_sum = -sum(losses)
    streak_w = streak_l = cur_w = cur_l = 0
    cum = []
    w = 0
    for i, x in enumerate(net, start=1):
        if x > 0:
            cur_w, cur_l, w = cur_w + 1, 0, w + 1
        elif x < 0:
            cur_l, cur_w = cur_l + 1, 0
        else:
            cur_w = cur_l = 0
        streak_w, streak_l = max(streak_w, cur_w), max(streak_l, cur_l)
        cum.append([closed[i - 1]["exit_time_ms"], w / i * 100])
    n = len(closed)
    avg_win = sum(wins) / len(wins) if wins else None
    avg_loss = sum(losses) / len(losses) if losses else None
    if n == 0:
        pf, pf_note = None, "no closed trades"
    elif not losses:
        pf, pf_note = None, "undefined: no losing trades"
    else:
        pf, pf_note = sum(wins) / loss_sum, None
    return {
        "trades": len(trades),
        "open": n_open,
        "closed": n,
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": n - len(wins) - len(losses),
        "win_rate_pct": len(wins) / n * 100 if n else None,
        "gross_pnl": sum(float(t["gross_pnl"]) for t in closed) if n else None,
        "net_pnl": sum(net) if n else None,
        "fees": sum(float(t["fees"]) for t in closed) if n else None,
        "profit_factor": pf,
        "profit_factor_note": pf_note,
        "avg_return_pct": sum(rets) / n if n else None,
        "expectancy_quote": sum(net) / n if n else None,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "avg_win_pct": _mean([r for r in rets if r > 0]),
        "avg_loss_pct": _mean([r for r in rets if r < 0]),
        "payoff_ratio": (avg_win / -avg_loss) if avg_win is not None and avg_loss else None,
        "largest_win": max(wins) if wins else None,
        "largest_loss": min(losses) if losses else None,
        "max_consecutive_wins": streak_w,
        "max_consecutive_losses": streak_l,
        "current_streak": (
            {"kind": "win", "length": cur_w}
            if cur_w
            else {"kind": "loss", "length": cur_l}
            if cur_l
            else None
        ),
        "cumulative_win_rate": cum,
        "returns_pct": rets,
        "unrealized_net_pnl": sum(
            float(t.get("unrealized_net_pnl") or 0.0) for t in trades if t["status"] == "open"
        )
        if n_open
        else None,
    }


def _mean(x: list[float]) -> float | None:
    return sum(x) / len(x) if x else None


def equity_points(res: BacktestResult, bar_ms: int) -> list[list[float]]:
    """[[close_time_ms, equity], ...] - the frozen curve, marked at each bar close."""
    eq = res.equity
    return [
        [int(t) + bar_ms, float(v)] for t, v in zip(eq.index, eq.to_numpy(dtype=float), strict=True)
    ]


def equity_metrics(
    points: list[list[float]],
    initial: float,
    start_ms: int,
    end_ms: int,
    trades: list[dict[str, Any]],
) -> dict[str, Any]:
    if not points:
        return {"available": False}
    t = np.array([p[0] for p in points], dtype=np.int64)
    v = np.array([p[1] for p in points], dtype=float)
    peak = np.maximum.accumulate(np.concatenate([[initial], v]))[1:]
    dd = v / peak - 1
    j = int(np.argmin(dd))
    pk = int(np.argmax(v[: j + 1])) if j > 0 else 0
    pk_t = int(t[pk]) if v[pk] >= initial else start_ms
    # time in market: union of [entry, exit or end) for every trade, over the window
    held = 0
    for tr in trades:
        a = max(int(tr["entry_time_ms"]), start_ms)
        b = int(tr["exit_time_ms"]) if tr.get("exit_time_ms") is not None else end_ms
        held += max(min(b, end_ms) - a, 0)
    span = max(end_ms - start_ms, 1)
    return {
        "available": True,
        "initial": initial,
        "final": float(v[-1]),
        "net_return_pct": (float(v[-1]) / initial - 1) * 100,
        "max_drawdown_pct": float(dd.min() * 100) if len(dd) else 0.0,
        "max_drawdown_peak_ms": pk_t,
        "max_drawdown_trough_ms": int(t[j]),
        "current_drawdown_pct": float(dd[-1] * 100),
        "peak_equity": float(peak[-1]),
        "exposure_pct": min(held / span, 1.0) * 100,
        "drawdown": [[int(a), float(b * 100)] for a, b in zip(t, dd, strict=True)],
        "daily_pnl": period_pnl(points, initial, "day"),
        "weekly_pnl": period_pnl(points, initial, "week"),
    }


def period_pnl(points: list[list[float]], initial: float, period: str) -> list[list[float]]:
    """Equity change per UTC day (or ISO week starting Monday), from the last mark of the
    previous period (or the initial equity) to the last mark of this one."""
    out: list[list[float]] = []
    prev = initial
    cur_key = None
    last = None
    for t, v in points:
        d = datetime.fromtimestamp((int(t) - 1) / 1000, UTC)  # a mark at 00:00 closes the prior day
        day0 = datetime(d.year, d.month, d.day, tzinfo=UTC)
        if period == "week":
            day0 = datetime.fromtimestamp(day0.timestamp() - day0.weekday() * 86400, UTC)
        key = int(day0.timestamp() * 1000)
        if cur_key is not None and key != cur_key:
            out.append([cur_key, float(last - prev)])  # type: ignore[operator]
            prev = last  # type: ignore[assignment]
        cur_key, last = key, v
    if cur_key is not None and last is not None:
        out.append([cur_key, float(last - prev)])
    return out
