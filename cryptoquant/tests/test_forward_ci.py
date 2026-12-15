"""The GitHub Actions driver's integrity checks (ops/forward_ci.py), offline."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("forward_ci", ROOT / "ops" / "forward_ci.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["forward_ci"] = mod
    spec.loader.exec_module(mod)
    return mod


ci = _load()
H4 = ci.H4_MS
HEADER = (",".join(ci.CANDLE_HEADER) + "\n").encode()


def candle(t: int) -> bytes:
    return f"{t},1.0,2.0,0.5,1.5,10.0,,,5.0,,forward\n".encode()


def base() -> dict[str, bytes]:
    return {
        "freeze.json": b'{"fingerprint": "x"}',
        "decisions.jsonl": b'{"bar_open_ms": 1}\n',
        "candles_4h.csv": HEADER + candle(0) + candle(H4),
        "paper_state.json": b'{"cash": 1}',
    }


def test_append_only_extension_is_valid() -> None:
    b = base()
    cur = dict(b)
    cur["decisions.jsonl"] += b'{"bar_open_ms": 2}\n'
    cur["candles_4h.csv"] += candle(2 * H4)
    cur["paper_state.json"] = b'{"cash": 2}'  # whole-file state may change
    cur["fills.jsonl"] = b'{"fill_id": 1}\n'  # new files may appear
    assert ci.ledger_problems(b, cur) == []


@pytest.mark.parametrize(
    ("change", "expect"),
    [
        (lambda c: c.update({"decisions.jsonl": b'{"bar_open_ms": 9}\n'}), "not an append"),
        (lambda c: c.pop("decisions.jsonl"), "deleted"),
        (lambda c: c.update({"freeze.json": b'{"fingerprint": "y"}'}), "immutable"),
        (lambda c: c.update({"decisions.jsonl": c["decisions.jsonl"] + b'{"bar_'}), "truncated"),
        (
            lambda c: c.update({"decisions.jsonl": c["decisions.jsonl"] + b'{"bar_open_ms": 1}\n'}),
            "duplicate",
        ),
        (
            lambda c: c.update({"candles_4h.csv": c["candles_4h.csv"] + candle(H4)}),
            "not strictly increasing",
        ),
        (lambda c: c.update({"paper_state.json": b"{not json"}), "invalid JSON"),
    ],
)
def test_violations_are_detected(change, expect: str) -> None:  # type: ignore[no-untyped-def]
    b = base()
    cur = dict(b)
    change(cur)
    probs = ci.ledger_problems(b, cur)
    assert any(expect in p for p in probs), probs


def test_slot_coverage_counts_timely_late_and_missed() -> None:
    s0 = 100 * H4
    ops = [
        {
            "type": "workflow_run",
            "status": "ok",
            "slot_close_ms": s0,
            "step_started_ms": s0 + 6 * 60_000,
        },
        {
            "type": "workflow_run",
            "status": "ok",
            "slot_close_ms": s0 + H4,
            "step_started_ms": s0 + H4 + 75 * 60_000,
        },  # late: beyond 60 min
        {"type": "workflow_run", "status": "failed", "slot_close_ms": s0 + 2 * H4},
    ]
    cov = ci.slot_coverage(ops, until_ms=s0 + 3 * H4 + 1, window_ms=60 * 60_000)
    assert cov["expected"] == 4
    assert cov["timely"] == 1 and cov["late_only"] == 1 and cov["failed_runs"] == 1
    assert cov["missed"] == [ci.iso(s0 + 2 * H4), ci.iso(s0 + 3 * H4)]


def test_ops_report_renders_from_a_ledger(tmp_path: Path) -> None:
    s0 = 100 * H4
    (tmp_path / "ops.jsonl").write_text(
        json.dumps(
            {
                "type": "workflow_run",
                "status": "ok",
                "slot_close_ms": s0,
                "step_started_ms": s0 + 1,
                "attempts": [{"attempt": 1, "exit_code": 0, "seconds": 101.0}],
                "preflight": {"fingerprint_ok": True},
                "schedule_lag_s": 42.0,
            }
        )
        + "\n"
    )
    (tmp_path / "decisions.jsonl").write_text('{"action": "no_trade"}\n')
    (tmp_path / "fills.jsonl").write_text(
        '{"status": "rejected", "reasons": ["no_run_within_delay"], "fill_id": 1}\n'
    )
    text = ci.ops_report(tmp_path, until_ms=s0 + 10)
    assert "Fingerprint verified in 1 of 1 runs" in text
    assert "no_run_within_delay" in text
    assert "median 101.0" in text


def test_frozen_paths_are_untouched_by_the_infrastructure() -> None:
    """The operations layer must not change anything the fingerprint or freeze covers."""
    freeze = json.loads((ROOT / "forward_ledger" / "freeze.json").read_text())
    out = subprocess.run(
        ["git", "diff", "--quiet", freeze["git_commit"], "--", *ci.FROZEN_PATHS],
        cwd=ROOT,
        check=False,
    )
    assert out.returncode == 0


def test_committed_ledger_reads_git_and_catches_a_rewrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Uses a real git repository: the committed snapshot must be non-empty, and a
    rewrite of an old record must be caught by the append-only rule itself."""
    repo = tmp_path / "repo"
    led = repo / "cryptoquant" / "forward_ledger"
    led.mkdir(parents=True)
    for name, data in base().items():
        (led / name).write_bytes(data)

    def g(*a: str) -> None:
        subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True)

    g("init", "-q")
    g("add", "-A")
    g("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    monkeypatch.chdir(repo / "cryptoquant")
    snap = ci.committed_ledger()
    assert snap == base()
    (led / "decisions.jsonl").write_bytes(b'{"bar_open_ms": 0}\n{"bar_open_ms": 2}\n')
    probs = ci.ledger_problems(snap, ci.working_ledger())
    assert any("not an append" in p for p in probs)
    ci.restore_ledger()
    assert ci.working_ledger() == base()


def test_missed_slots_since_previous_run_are_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped schedule leaves no record of its own; the next run must count the gap."""
    led = tmp_path / "forward_ledger"
    led.mkdir()
    s0 = 100 * H4
    (led / "ops.jsonl").write_text(
        json.dumps({"type": "workflow_run", "mode": "production", "slot_close_ms": s0}) + "\n"
    )
    monkeypatch.chdir(tmp_path)
    for k in ("GITHUB_REPOSITORY", "GITHUB_RUN_ID"):
        monkeypatch.delenv(k, raising=False)
    args = type("A", (), {"mode": "production", "branch": "forward-ledger"})()
    row = ci._base_row(args, s0 + 3 * H4 + 6 * 60_000, "none")
    assert row["slot_close_ms"] == s0 + 3 * H4
    assert row["missed_slots_since_last_run"] == 2  # slots s0+1 and s0+2 had no run
    row = ci._base_row(args, s0 + H4 + 60_000, "none")
    assert row["missed_slots_since_last_run"] == 0


def test_weekly_report_is_due_on_monday_and_catches_up_after_a_drop() -> None:
    monday0 = 1797811200000  # 2026-12-21 00:00 UTC (a Monday)
    assert ci.iso(monday0) == "2026-12-21T00:00:00Z"
    tue = monday0 + 6 * H4
    assert ci._weekly_due("schedule", monday0, "production", [])
    assert not ci._weekly_due("push", monday0, "production", [])
    done = [{"mode": "production", "weekly_report": True, "slot_close_ms": monday0 - 7 * 6 * H4}]
    assert not ci._weekly_due("schedule", monday0 - 6 * H4, "production", done)  # Sunday 20:00
    # The Monday run was dropped: Tuesday's run catches up (last report > 7 days ago).
    assert ci._weekly_due("schedule", tue, "production", done)
    # First run after launch produces a report.
    assert ci._weekly_due("schedule", tue, "production", [])
