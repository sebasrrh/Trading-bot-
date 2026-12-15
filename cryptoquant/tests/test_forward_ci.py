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


# --- heartbeat step: the exact `run:` script from the workflow, with a fake curl ---------

WORKFLOW = ROOT.parent / ".github" / "workflows" / "forward-step.yml"
FAKE_URL = "https://hc-ping.example/00000000-fake-test-uuid"


def _heartbeat_step() -> dict[str, str]:
    yaml = pytest.importorskip("yaml")
    wf = yaml.safe_load(WORKFLOW.read_text())
    (job,) = wf["jobs"].values()
    (step,) = [s for s in job["steps"] if s.get("name", "").startswith("Heartbeat")]
    return step


def _heartbeat(
    tmp_path: Path,
    *,
    url: str,
    status: str,
    outcome: str,
    mode: str = "production",
    curl_exit: int = 0,
) -> tuple[subprocess.CompletedProcess[str], list[str], str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log, summary = tmp_path / "curl.log", tmp_path / "summary.md"
    log.write_text("")
    summary.write_text("")
    curl = bin_dir / "curl"
    curl.write_text(
        '#!/bin/bash\nfor a in "$@"; do last="$a"; done\n'
        'echo "$last" >> "$CURL_LOG"\necho "curl: error for $last" >&2\nexit "$CURL_EXIT"\n'
    )
    curl.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "CURL_LOG": str(log),
        "CURL_EXIT": str(curl_exit),
        "HEARTBEAT_URL": url,
        "RUN_STATUS": status,
        "RUN_OUTCOME": outcome,
        "MODE": mode,
        "GITHUB_STEP_SUMMARY": str(summary),
    }
    r = subprocess.run(
        ["bash", "-e", "-c", _heartbeat_step()["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return r, log.read_text().split(), summary.read_text()


def test_heartbeat_step_runs_always() -> None:
    step = _heartbeat_step()
    assert step["if"] == "always()"
    assert step["env"]["HEARTBEAT_URL"] == "${{ secrets.FORWARD_HEARTBEAT_URL }}"
    assert step["env"]["RUN_OUTCOME"] == "${{ steps.run.outcome }}"


@pytest.mark.parametrize(
    ("status", "outcome", "expected"),
    [
        ("ok", "success", ""),  # step ok and ledger pushed (exit 0)
        ("ok", "failure", "/fail"),  # step ok but the push failed (exit 1)
        ("failed", "failure", "/fail"),  # all retries exhausted
        ("refused", "failure", "/fail"),  # fingerprint or preflight refusal
        ("discarded_invalid", "failure", "/fail"),
        ("", "failure", "/fail"),  # ledger invalid at the end: no outputs written
        ("", "cancelled", "/fail"),  # cancelled or timed out
        ("", "skipped", "/fail"),  # an earlier step (checkout, install) failed
    ],
)
def test_heartbeat_ping_kind(tmp_path: Path, status: str, outcome: str, expected: str) -> None:
    r, pings, summary = _heartbeat(tmp_path, url=FAKE_URL, status=status, outcome=outcome)
    assert r.returncode == 0
    assert pings == [FAKE_URL + expected]
    assert ("fail ping sent" if expected else "success ping sent") in summary
    assert FAKE_URL not in r.stdout + r.stderr + summary  # the URL is never printed


def test_heartbeat_missing_secret_is_visible_and_safe(tmp_path: Path) -> None:
    r, pings, summary = _heartbeat(tmp_path, url="", status="ok", outcome="success")
    assert r.returncode == 0 and pings == []
    assert "::warning title=Heartbeat not configured::" in r.stdout
    assert "not configured" in summary


def test_heartbeat_rejects_non_https(tmp_path: Path) -> None:
    r, pings, _ = _heartbeat(
        tmp_path, url="http://insecure.example/x", status="ok", outcome="success"
    )
    assert r.returncode == 0 and pings == []
    assert "::error title=Heartbeat misconfigured::" in r.stdout
    assert "insecure.example" not in r.stdout + r.stderr


def test_heartbeat_test_mode_never_pings(tmp_path: Path) -> None:
    r, pings, summary = _heartbeat(
        tmp_path, url=FAKE_URL, status="ok", outcome="success", mode="test"
    )
    assert r.returncode == 0 and pings == []
    assert "secret set; test mode" in summary


def test_heartbeat_delivery_failure_warns_without_leaking(tmp_path: Path) -> None:
    r, pings, summary = _heartbeat(
        tmp_path, url=FAKE_URL, status="ok", outcome="success", curl_exit=6
    )
    assert r.returncode == 0 and pings == [FAKE_URL]
    assert "::warning title=Heartbeat ping failed::" in r.stdout
    assert FAKE_URL not in r.stdout + r.stderr + summary


# --- ledger hygiene: only known record files may be committed ----------------------------


@pytest.mark.parametrize(
    "name", ["paper_state.json.tmp", "decisions.jsonl.tmp", "notes.txt", ".DS_Store"]
)
def test_unexpected_files_are_rejected(name: str) -> None:
    """An interrupted write_json_atomic leaves `<file>.tmp`; it must never reach the
    authoritative ledger (`git add forward_ledger/` would otherwise commit it)."""
    cur = dict(base())
    cur[name] = b"{}"
    probs = ci.ledger_problems(base(), cur)
    assert any(name in p and "unexpected" in p for p in probs)


def test_ledger_subdirectory_is_rejected(tmp_path: Path) -> None:
    root = tmp_path / "forward_ledger"
    (root / "nested").mkdir(parents=True)
    (root / "nested" / "x.jsonl").write_bytes(b"{}\n")
    (root / "runs.jsonl").write_bytes(b'{"a": 1}\n')
    probs = ci.ledger_problems({}, ci.working_ledger(root))
    assert any("nested/" in p and "unexpected" in p for p in probs)


def test_leftover_temp_file_is_removed_by_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulates a runner killed inside write_json_atomic during the final attempt: the
    run is discarded and the restore removes the stray temp file."""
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
    (led / "paper_state.json.tmp").write_bytes(b'{"cash": 9')
    (led / "decisions.jsonl").write_bytes(base()["decisions.jsonl"] + b'{"bar_open_ms": 2}\n')
    snap = ci.committed_ledger()
    assert ci.ledger_problems(snap, ci.working_ledger())
    ci.restore_ledger()
    assert ci.working_ledger() == base()


def test_heartbeat_secret_is_scoped_to_the_heartbeat_step_only() -> None:
    """The secret must never reach the run step (driver, frozen step, ledger, artifacts)."""
    text = WORKFLOW.read_text()
    assert text.count("secrets.") == 1
    assert text.count("secrets.FORWARD_HEARTBEAT_URL") == 1
    assert "secrets." in str(_heartbeat_step()["env"])
