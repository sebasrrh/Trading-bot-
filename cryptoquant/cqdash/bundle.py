"""Assemble the dashboard document for one ledger snapshot.

Every record carries a ``record_class``:

* ``forward``    - recorded by the forward experiment on the production ledger;
* ``test``       - the same record types on the TEST ledger (infrastructure tests only);
* ``historical`` - reconstructed from the stored warm-up candles with the frozen rule
  (in-sample, never forward evidence, never shown as a live trade).

``availability`` lists every dashboard figure with whether the data supports it and why
not, so the UI shows N/A with a reason instead of a number it cannot back.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from cqdash import analytics as an
from cqdash.health import build_health, sanitize
from cqdash.records import Issue, load_records
from cqdash.sources import Snapshot
from cryptoquant.config import AppConfig
from cryptoquant.forward.frozen import H4, M15

SCHEMA_VERSION = 1


def clean(o: Any) -> Any:
    """JSON-safe copy: numpy scalars to Python, NaN/inf to None, tuples to lists."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, list | tuple):
        return [clean(v) for v in o]
    if isinstance(o, np.bool_ | bool):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating | float):
        f = float(o)
        return f if math.isfinite(f) else None
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, pd.Timestamp):
        return int(o.value // 1_000_000)
    return o


def _freeze_summary(freeze: dict[str, Any] | None) -> dict[str, Any] | None:
    if freeze is None:
        return None
    cfg = freeze.get("experiment_config") or {}
    keys = (
        "strategy",
        "strategy_version",
        "git_commit",
        "fingerprint",
        "code_sha256",
        "frozen_at_ms",
        "forward_start_ms",
        "warmup_start_ms",
        "initial_equity_quote",
        "risk_checks_not_applicable",
    )
    out = {k: freeze.get(k) for k in keys}
    out["market"] = cfg.get("market")
    out["strategy_config"] = cfg.get("strategy")
    out["costs"] = cfg.get("costs")
    out["risk"] = cfg.get("risk")
    out["forward"] = cfg.get("forward")
    out["sizing"] = cfg.get("sizing")
    return out


def _ledger_view(
    trades: list[dict[str, Any]], points: list[list[float]], initial: float, start: int, end: int
) -> dict[str, Any]:
    return {
        "trades": trades,
        "metrics": an.trade_metrics(trades),
        "equity": points,
        "equity_metrics": an.equity_metrics(points, initial, start, end, trades),
    }


def _signals_forward(rec: Any, window_ms: int, cls: str) -> list[dict[str, Any]]:
    by_bar: dict[int, list[dict[str, Any]]] = {}
    for f in rec.fills:
        if f.get("decision_bar_open_ms") is not None:
            by_bar.setdefault(int(f["decision_bar_open_ms"]), []).append(f)
    out = []
    for d in rec.decisions:
        delay = int(d["record_delay_ms"])
        orders = by_bar.get(int(d["bar_open_ms"]), [])
        out.append(
            {
                "record_class": cls,
                "asset": "BTC/USDT",
                "timeframe": "4h",
                "bar_open_ms": d["bar_open_ms"],
                "decision_at_ms": d["decision_at_ms"],
                "recorded_at_ms": d["recorded_at_ms"],
                "record_delay_ms": delay,
                "direction": "LONG" if d["state_long"] else "FLAT",
                "action": d["action"],
                "close": d["close"],
                "ema_fast": d["ema_fast"],
                "ema_slow": d["ema_slow"],
                "ema_spread_pct": (d["ema_fast"] / d["ema_slow"] - 1) * 100
                if d["ema_slow"]
                else None,
                "validity": "timely" if delay <= window_ms else "expired",
                "order_due": d["action"] in ("enter", "exit"),
                "orders": [
                    {
                        "fill_id": f["fill_id"],
                        "kind": f["kind"],
                        "status": f["status"],
                        "reasons": f.get("reasons") or [],
                    }
                    for f in orders
                ],
            }
        )
    return out


def _activity(rec: Any, cls: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for d in rec.decisions[-40:]:
        items.append(
            {
                "at_ms": d["recorded_at_ms"],
                "kind": "signal",
                "record_class": cls,
                "text": f"4h decision {d['action']} ({'LONG' if d['state_long'] else 'FLAT'})",
                "ref_ms": d["decision_at_ms"],
            }
        )
    for f in rec.fills[-40:]:
        txt = f"paper {f['kind']} {f['status']}"
        if f["status"] == "rejected":
            txt += ": " + ", ".join(str(r).split(":")[0] for r in f.get("reasons") or [])
        items.append(
            {"at_ms": f["executed_at_ms"], "kind": "order", "record_class": cls, "text": txt}
        )
    for o in [o for o in rec.ops if o.get("type") == "workflow_run"][-40:]:
        items.append(
            {
                "at_ms": o.get("script_finished_ms") or o["slot_close_ms"],
                "kind": "run",
                "record_class": "test" if o.get("mode") == "test" else cls,
                "text": f"workflow run {o.get('run_id')} ({o.get('event')}): {o.get('status')}",
            }
        )
    for e in rec.events[-40:]:
        items.append(
            {
                "at_ms": e["at_ms"],
                "kind": "event",
                "record_class": cls,
                "text": sanitize(e["type"], 80),
            }
        )
    items.sort(key=lambda x: x["at_ms"] or 0, reverse=True)
    return items[:60]


def availability(
    fwd: dict[str, Any] | None, hist: dict[str, Any] | None, rec: Any
) -> list[dict[str, Any]]:
    has_fills = any(f["status"] == "filled" for f in rec.fills)
    rows = [
        (
            "Signals (forward)",
            bool(rec.decisions),
            "decisions.jsonl",
            "no forward 4h bar has been recorded yet",
        ),
        (
            "Paper trades",
            has_fills,
            "fills.jsonl (status=filled)",
            "no paper order has been filled yet",
        ),
        (
            "Signal-ledger trades (forward)",
            fwd is not None,
            "candles_15m.csv (forward) + frozen simulate_state",
            "no forward 15m candles stored yet",
        ),
        (
            "Equity curves (forward)",
            fwd is not None,
            "frozen paper_result / simulate_state",
            "no forward 15m candles stored yet",
        ),
        (
            "Historical reconstruction",
            hist is not None,
            "candles_4h.csv (warmup) + frozen ema_state/simulate_state",
            "not enough warm-up bars",
        ),
        (
            "SHORT trades",
            False,
            "-",
            "the protocol is long/flat only (no shorts): always N/A, not zero",
        ),
        (
            "Signal confidence",
            False,
            "-",
            "the frozen rule is a binary EMA state; it produces no confidence measure",
        ),
        (
            "Risk/reward (R multiples)",
            False,
            "-",
            "the rule has no stop or target, so R is undefined (protocol §5)",
        ),
        (
            "Performance by asset / timeframe",
            True,
            "protocol scope",
            "single asset (BTC/USDT) and single decision timeframe (4h)",
        ),
        (
            "Heartbeat status",
            False,
            "external monitor",
            "the heartbeat outcome is not written to the ledger",
        ),
        (
            "Order-book replay of paper fills",
            False,
            "-",
            "only book summaries are stored (protocol §4.2)",
        ),
    ]
    return [
        {"item": a, "available": b, "source": c, "reason": None if b else d} for a, b, c, d in rows
    ]


def build_bundle(
    snap: Snapshot, cfg: AppConfig, now_ms: int, dashboard_fingerprint: str | None
) -> dict[str, Any]:
    if not snap.available or snap.root is None:
        return clean(
            {
                "schema": SCHEMA_VERSION,
                "source": snap.describe(),
                "available": False,
                "error": snap.error,
                "generated_at_ms": now_ms,
            }
        )
    rec = load_records(snap.root)
    extra: list[dict[str, Any]] = []
    cls = "test" if rec.ledger_class == "test" else "forward"
    window_ms = cfg.forward.max_execution_delay_minutes * 60_000
    fstart = int(rec.freeze["forward_start_ms"]) if rec.freeze else None

    h4_all = m15 = pd.DataFrame()
    try:
        h4_all, m15 = an.frames(snap.root)
    except Exception as exc:  # the frozen loader rejects duplicates/disorder
        rec.issues.append(
            Issue("candles", None, "error", f"frozen candle loader refused the data: {exc}")
        )
    fwd = hist = official = None
    errors: dict[str, str] = {}
    if fstart is not None and not h4_all.empty:
        try:
            fwd = an.forward_results(cfg, h4_all, m15, fstart, rec.fills)
        except Exception as exc:
            errors["forward"] = sanitize(exc, 300)
        try:
            hist = an.historical(cfg, h4_all, fstart)
        except Exception as exc:
            errors["historical"] = sanitize(exc, 300)
        try:
            official = an.official_report(cfg, snap.root, now_ms)
        except Exception as exc:
            errors["official_report"] = sanitize(exc, 300)

    initial = (rec.freeze or {}).get("initial_equity_quote") or 0.0
    forward: dict[str, Any] = {"available": fwd is not None, "start_ms": fstart}
    paper_res = fwd["results"]["paper"] if fwd else None
    ptrades = an.paper_trades(rec.fills, paper_res, extra)
    for t in ptrades:
        t["record_class"] = cls
    if fwd:
        s, e = fwd["start_ms"], fwd["end_ms"]
        forward["end_ms"] = e
        forward["ledgers"] = {
            "paper": _ledger_view(ptrades, an.equity_points(paper_res, M15.ms), initial, s, e),
            "signal": _ledger_view(
                an.model_trades(
                    fwd["results"]["signal"],
                    fwd["costs"],
                    prefix="S",
                    record_class=cls,
                    ledger="signal",
                    bar_ms=M15.ms,
                ),
                an.equity_points(fwd["results"]["signal"], M15.ms),
                initial,
                s,
                e,
            ),
            "buy_hold": {"equity": an.equity_points(fwd["results"]["buy_hold"], M15.ms)},
            "no_trade": {"equity": an.equity_points(fwd["results"]["no_trade"], M15.ms)},
        }
    else:
        forward["ledgers"] = {"paper": _ledger_view(ptrades, [], initial, fstart or 0, now_ms)}

    historical: dict[str, Any] = {"available": hist is not None}
    if hist:
        s, e = hist["start_ms"], hist["end_ms"]
        historical.update(
            start_ms=s,
            end_ms=e,
            seed_bars=hist["seed_bars"],
            signals=[
                dict(
                    x,
                    record_class="historical",
                    asset="BTC/USDT",
                    timeframe="4h",
                    direction="LONG" if x["state_long"] else "FLAT",
                    ema_spread_pct=(x["ema_fast"] / x["ema_slow"] - 1) * 100
                    if x["ema_fast"] and x["ema_slow"]
                    else None,
                    validity="reconstructed",
                )
                for x in hist["signals"]
            ],
            ledgers={
                "signal": _ledger_view(
                    an.model_trades(
                        hist["results"]["signal"],
                        hist["costs"],
                        prefix="H",
                        record_class="historical",
                        ledger="signal",
                        bar_ms=H4.ms,
                    ),
                    an.equity_points(hist["results"]["signal"], H4.ms),
                    initial,
                    s,
                    e,
                ),
                "buy_hold": {"equity": an.equity_points(hist["results"]["buy_hold"], H4.ms)},
            },
        )

    rejected = [dict(f, record_class=cls) for f in rec.fills if f["status"] == "rejected"]
    off = None
    if official is not None:
        off = {
            "evaluation": official.get("evaluation"),
            "weeks_observed": official.get("weeks_observed"),
            "monitoring": official.get("monitoring"),
            "execution_accuracy": official.get("execution_accuracy"),
            "decisions": official.get("decisions"),
            "status": official.get("status"),
            "results": {
                k: {
                    "equity": v.get("equity"),
                    "trades": v.get("trades"),
                    "completed_trades": v.get("completed_trades"),
                    "costs": v.get("costs"),
                }
                for k, v in (official.get("results") or {}).items()
            },
        }
    rec.issues.extend(Issue(i["file"], i["line"], i["severity"], i["message"]) for i in extra)
    health = build_health(
        rec, snap, now_ms, cfg.forward.max_execution_delay_minutes, dashboard_fingerprint
    )
    return clean(
        {
            "schema": SCHEMA_VERSION,
            "available": True,
            "generated_at_ms": now_ms,
            "source": snap.describe(),
            "ledger_class": rec.ledger_class,
            "freeze": _freeze_summary(rec.freeze),
            "paper_state": rec.paper_state,
            "forward": forward,
            "historical": historical,
            "signals": _signals_forward(rec, window_ms, cls),
            "rejected_orders": rejected,
            "price": an.price_series(h4_all, cfg) if not h4_all.empty else [],
            "activity": _activity(rec, cls),
            "official_report": off,
            "health": health,
            "availability": availability(fwd, hist, rec),
            "compute_errors": errors,
            "config": {
                "window_minutes": cfg.forward.max_execution_delay_minutes,
                "dashboard_fingerprint": dashboard_fingerprint,
            },
        }
    )
