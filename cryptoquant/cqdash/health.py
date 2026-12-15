"""Operational state of the experiment, from the ledger only.

Slot coverage and the structural ledger checks are the ones the workflow itself uses
(``ops/forward_ci.py``: ``slot_coverage``, ``ledger_problems``), loaded read-only. The
heartbeat outcome is not written to the ledger (the heartbeat step runs after the ledger
push), so it is reported as *not recorded* rather than guessed. Text shown from logs is
sanitised: URLs lose their path and query, and token-shaped strings are masked.
"""

from __future__ import annotations

import importlib.util
import re
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

from cqdash.records import Records
from cqdash.sources import Snapshot

H4_MS = 4 * 3_600_000
SLOT_OFFSET_MS = 5 * 60_000
OK_STATUS = "ok"
_URL = re.compile(r"\b(https?)://([^/\s\"'<>]+)[^\s\"'<>]*", re.IGNORECASE)
_TOKEN = re.compile(
    r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,})\b"
)
_AUTH = re.compile(
    r"(?i)(authorization|bearer|api[_-]?key|secret|token|password)([\"']?\s*[:=]\s*)[^\s,\"']+"
)


def sanitize(text: Any, limit: int = 600) -> str:
    s = str(text)
    s = _URL.sub(lambda m: f"{m.group(1)}://{m.group(2)}/[redacted]", s)
    s = _TOKEN.sub("[redacted-token]", s)
    s = _AUTH.sub(lambda m: f"{m.group(1)}{m.group(2)}[redacted]", s)
    return s[:limit] + ("…" if len(s) > limit else "")


@lru_cache(maxsize=1)
def forward_ci() -> ModuleType:
    """The workflow driver module, loaded by path (it has no import-time side effects)."""
    path = Path(__file__).resolve().parents[1] / "ops" / "forward_ci.py"
    spec = importlib.util.spec_from_file_location("forward_ci_readonly", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def slot_close(ms: int) -> int:
    return (ms - SLOT_OFFSET_MS) // H4_MS * H4_MS


def _status(level: str, label: str, detail: str = "") -> dict[str, str]:
    return {"level": level, "label": label, "detail": detail}


def workflow_rows(rec: Records) -> list[dict[str, Any]]:
    return [o for o in rec.ops if o.get("type") == "workflow_run"]


def experiment_state(rec: Records, snap: Snapshot, now_ms: int, window_ms: int) -> dict[str, Any]:
    fstart = int(rec.freeze["forward_start_ms"]) if rec.freeze else None
    rows = workflow_rows(rec)
    mode = "test" if rec.ledger_class == "test" else "production"
    mine = [o for o in rows if o.get("mode") == mode]
    risk = (rec.paper_state or {}).get("risk") or {}
    base: dict[str, Any] = {
        "mode": mode,
        "ledger_class": rec.ledger_class,
        "forward_start_ms": fstart,
    }
    if rec.freeze is None:
        return base | _status("critical", "NO FREEZE", "this ledger has no freeze.json")
    if rec.ledger_class == "test":
        return base | _status(
            "warning", "TEST LEDGER", "infrastructure test data - never forward evidence"
        )
    if snap.spec.expect == "production" and rec.test_marker:
        return base | _status(
            "critical", "MISCONFIGURED", "production source carries the TEST_LEDGER marker"
        )
    if not mine:
        return base | _status(
            "neutral",
            "NOT STARTED",
            "no production workflow run is recorded; the experiment has not been launched",
        )
    last = mine[-1]
    if risk.get("halted"):
        return base | _status(
            "critical", "HALTED", f"risk gate halt: {risk.get('halt_reason') or 'drawdown'}"
        )
    if last.get("status") == "refused":
        return base | _status("critical", "REFUSED", "the latest run was refused by the preflight")
    due = slot_close(now_ms)
    last_slot = int(last["slot_close_ms"])
    if due - last_slot >= H4_MS and now_ms - due > window_ms + SLOT_OFFSET_MS:
        missed = (due - last_slot) // H4_MS
        return base | _status("serious", "STALLED", f"no run for the last {missed} slot(s)")
    if last.get("status") != OK_STATUS:
        return base | _status("warning", "DEGRADED", f"latest run status: {last.get('status')}")
    return base | _status("good", "RUNNING", "the latest scheduled slot was served")


def build_health(
    rec: Records,
    snap: Snapshot,
    now_ms: int,
    window_minutes: int,
    dashboard_fingerprint: str | None,
) -> dict[str, Any]:
    fci = forward_ci()
    window_ms = window_minutes * 60_000
    rows = workflow_rows(rec)
    mode = "test" if rec.ledger_class == "test" else "production"
    mine = [o for o in rows if o.get("mode") == mode]
    ok = [o for o in mine if o.get("status") == OK_STATUS]
    bad = [o for o in mine if o.get("status") != OK_STATUS]
    freeze_fp = (rec.freeze or {}).get("fingerprint")

    def run_view(o: dict[str, Any] | None) -> dict[str, Any] | None:
        if o is None:
            return None
        pre = o.get("preflight") or {}
        return {
            "run_id": o.get("run_id"),
            "run_attempt": o.get("run_attempt"),
            "event": o.get("event"),
            "status": o.get("status"),
            "slot_close_ms": o.get("slot_close_ms"),
            "finished_ms": o.get("script_finished_ms"),
            "execution_delay_s": o.get("execution_delay_s"),
            "schedule_lag_s": o.get("schedule_lag_s"),
            "late": o.get("late"),
            "missed_slots_since_last_run": o.get("missed_slots_since_last_run"),
            "fingerprint_ok": pre.get("fingerprint_ok"),
            "problems": [sanitize(p, 300) for p in (pre.get("problems") or [])][:10],
            "discarded": [sanitize(p, 300) for p in (o.get("discarded") or [])][:10],
            "runner": o.get("runner"),
        }

    coverage = fci.slot_coverage(mine, now_ms, window_ms) if mine else None
    step_runs = rec.runs
    fp_mismatch = [r for r in step_runs if r.get("fingerprint") not in (None, freeze_fp)]
    refused = [r for r in step_runs if r.get("status") == "refused_fingerprint"]

    # structural checks: the workflow's own verifier, run against the snapshot's bytes
    files = {name: (snap.root / name).read_bytes() for name in snap.files} if snap.root else {}
    structural = [sanitize(p, 300) for p in fci.ledger_problems({}, files)] if files else []

    h4 = rec.candles.get("4h") or []
    m15 = rec.candles.get("15m") or []
    last_run = step_runs[-1] if step_runs else None
    data_last = (last_run or {}).get("data") or {}
    commit_age = now_ms - snap.commit_time_ms if snap.commit_time_ms else None

    errors: list[dict[str, Any]] = []
    for o in mine:
        if o.get("status") != OK_STATUS:
            for a in o.get("attempts") or []:
                if a.get("exit_code") not in (0, None) or a.get("killed"):
                    errors.append(
                        {
                            "at_ms": a.get("finished_ms") or o.get("script_finished_ms"),
                            "source": "workflow",
                            "kind": f"attempt {a.get('attempt')} exit {a.get('exit_code')}"
                            + (" (killed)" if a.get("killed") else ""),
                            "detail": sanitize(a.get("stderr_tail") or "", 400),
                        }
                    )
            for p in (o.get("preflight") or {}).get("problems") or []:
                errors.append(
                    {
                        "at_ms": o.get("script_finished_ms"),
                        "source": "preflight",
                        "kind": "refused",
                        "detail": sanitize(p, 300),
                    }
                )
            for p in o.get("discarded") or []:
                errors.append(
                    {
                        "at_ms": o.get("script_finished_ms"),
                        "source": "verifier",
                        "kind": "discarded",
                        "detail": sanitize(p, 300),
                    }
                )
    for e in rec.events:
        detail = {k: v for k, v in e.items() if k not in ("at_ms", "type", "_line")}
        errors.append(
            {
                "at_ms": e["at_ms"],
                "source": "step",
                "kind": e["type"],
                "detail": sanitize(detail, 300),
            }
        )
    for r in step_runs:
        obs = (r.get("paper") or {}).get("observation") or {}
        if obs.get("error"):
            errors.append(
                {
                    "at_ms": r["run_at_ms"],
                    "source": "book",
                    "kind": "observation_error",
                    "detail": sanitize(obs["error"], 300),
                }
            )
    errors.sort(key=lambda e: e.get("at_ms") or 0, reverse=True)

    return {
        "now_ms": now_ms,
        "state": experiment_state(rec, snap, now_ms, window_ms),
        "last_success": run_view(ok[-1] if ok else None),
        "last_failure": run_view(bad[-1] if bad else None),
        "workflow_runs": {
            "total": len(mine),
            "ok": len(ok),
            "not_ok": len(bad),
            "by_status": _count(o.get("status") for o in mine),
            "other_mode_rows": len(rows) - len(mine),
        },
        "heartbeat": {
            "level": "neutral",
            "label": "NOT RECORDED",
            "detail": (
                "The heartbeat ping is sent by the workflow after the ledger push and is not "
                "written to the ledger. Its state lives in the external monitor "
                "(Healthchecks.io); its URL is a secret and is never read by the dashboard."
            ),
        },
        "ledger_sync": {
            "source": snap.spec.id,
            "kind": snap.spec.kind,
            "target": snap.spec.target,
            "commit": snap.commit,
            "commit_subject": snap.commit_subject,
            "commit_time_ms": snap.commit_time_ms,
            "commit_age_ms": commit_age,
            "loaded_at_ms": snap.loaded_at_ms,
            "signature": snap.signature,
            "files": snap.files,
            "note": (
                "Git sources show the last fetched state of the ref. Run "
                "`git fetch origin forward-ledger` (or start the dashboard with "
                "--fetch-every) to see new runs."
                if snap.spec.kind == "git"
                else "Directory snapshot: refreshed when its files change."
            ),
        },
        "market_data": {
            "h4_rows": len(h4),
            "m15_rows": len(m15),
            "h4_forward_rows": sum(1 for c in h4 if c["provenance"] == "forward"),
            "h4_last_open_ms": h4[-1]["open_time_ms"] if h4 else None,
            "h4_last_close_ms": h4[-1]["open_time_ms"] + H4_MS if h4 else None,
            "m15_last_close_ms": m15[-1]["open_time_ms"] + 900_000 if m15 else None,
            "last_run_stale": {tf: (data_last.get(tf) or {}).get("stale") for tf in ("h4", "m15")},
            "last_run_clock": data_last.get("clock"),
        },
        "processing": {
            "last_decision_delay_ms": rec.decisions[-1]["record_delay_ms"]
            if rec.decisions
            else None,
            "decision_delays_ms": [
                [d["decision_at_ms"], d["record_delay_ms"]] for d in rec.decisions
            ],
            "window_minutes": window_minutes,
            "late_decisions": sum(1 for d in rec.decisions if d["record_delay_ms"] > window_ms),
        },
        "coverage": (
            None
            if coverage is None
            else {
                **coverage,
                "missed": coverage["missed"][-50:],
                "missed_count": len(coverage["missed"]),
            }
        ),
        "fingerprint": {
            "freeze": freeze_fp,
            "frozen_commit": (rec.freeze or {}).get("git_commit"),
            "last_preflight": (mine[-1].get("preflight") or {}).get("computed_fingerprint")
            if mine
            else None,
            "last_preflight_ok": (mine[-1].get("preflight") or {}).get("fingerprint_ok")
            if mine
            else None,
            "step_runs_checked": len(step_runs),
            "step_runs_mismatch": len(fp_mismatch),
            "step_runs_refused": len(refused),
            "dashboard_environment": dashboard_fingerprint,
            "dashboard_matches_freeze": (
                dashboard_fingerprint == freeze_fp if dashboard_fingerprint and freeze_fp else None
            ),
        },
        "integrity": {
            "structural_problems": structural,
            "record_issues": [i.as_dict() for i in rec.issues][:200],
            "record_issue_count": len(rec.issues),
            "counts": rec.counts,
            "test_marker": rec.test_marker,
            "expected": snap.spec.expect,
        },
        "errors": errors[:100],
        "error_count": len(errors),
        "recent_workflow_runs": [run_view(o) for o in reversed(mine[-30:])],
        "recent_step_runs": [_step_view(r) for r in reversed(step_runs[-30:])],
    }


def _step_view(r: dict[str, Any]) -> dict[str, Any]:
    paper = r.get("paper") or {}
    obs = paper.get("observation") or {}
    stream = obs.get("stream") or {}
    data = r.get("data") or {}
    return {
        "run_at_ms": r.get("run_at_ms"),
        "status": r.get("status"),
        "safety_mode": r.get("safety_mode"),
        "decisions_appended": r.get("decisions_appended"),
        "h4_appended": (data.get("h4") or {}).get("appended"),
        "m15_appended": (data.get("m15") or {}).get("appended"),
        "stale": any((data.get(tf) or {}).get("stale") for tf in ("h4", "m15")),
        "liquidity_ok": obs.get("liquidity_ok"),
        "observation_error": sanitize(obs["error"], 120) if obs.get("error") else None,
        "ws_messages": stream.get("messages"),
        "position_after": paper.get("position_after"),
        "equity_mark": paper.get("equity_mark"),
        "order": (paper.get("order") or {}).get("status"),
    }


def _count(values: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return out
