"""GitHub Actions driver for the frozen Phase 6 forward experiment.

This file is OUTSIDE the experiment fingerprint on purpose: it only schedules, verifies,
persists and reports. It never decides, prices or sizes anything; every decision and
every paper fill comes from the frozen ``cryptoquant forward-step``.

Subcommands (run from the ``cryptoquant/`` directory of a checkout of the ledger branch):

* ``run``         preflight -> forward-step (bounded retries) -> verify -> ops row ->
                  commit -> push (never forced). Exit 0 ok, 1 failed, 3 refused.
* ``verify``      check the working ledger against HEAD (append-only, parseable, unique).
* ``ops-report``  write docs/FORWARD_OPS_REPORT.md from the ledger.

Rules enforced here (docs/FORWARD_OPERATIONS.md):

* Production runs only on branch ``forward-ledger`` without the test marker; test runs
  only on ``forward-ledger-test`` with the marker. The two ledgers can never mix.
* The code under src/, config/ and pyproject.toml must be byte-identical to the frozen
  commit, and the fingerprint must equal freeze.json and the value pinned in the
  workflow. Otherwise nothing runs.
* Existing ledger records are never modified or removed: every JSONL/CSV file must be a
  byte-prefix extension of the committed one. A run whose output fails this check is
  discarded (the committed ledger is restored) and the failure is recorded.
* A push is never forced. If the remote branch moved, the run fails and the ledger is
  kept as a workflow artifact for manual reconciliation.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

H4_MS = 4 * 3_600_000
SLOT_OFFSET_MS = 5 * 60_000  # runs are scheduled at close + 5 min
LEDGER = Path("forward_ledger")
PROD_BRANCH = "forward-ledger"
TEST_BRANCH = "forward-ledger-test"
TEST_MARKER = "TEST_LEDGER"
FROZEN_PATHS = ("src", "config", "pyproject.toml")
REWRITABLE = {"paper_state.json", "report.json"}  # whole-file state / generated output
IMMUTABLE = {"freeze.json"}
REPORT_FILES = ("docs/FORWARD_REPORT.md", "docs/FORWARD_OPS_REPORT.md")
CANDLE_HEADER = [
    "open_time_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "provenance",
]
UNIQUE_KEYS = {"decisions.jsonl": "bar_open_ms", "fills.jsonl": "fill_id"}
ATTEMPTS = 3
ATTEMPT_TIMEOUT_S = 360
RETRY_WAIT_S = 45


def now_ms() -> int:
    return time.time_ns() // 1_000_000


def iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*args: str, check: bool = True) -> str:
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


# --------------------------------------------------------------------------- ledger checks
def committed_ledger(ref: str = "HEAD") -> dict[str, bytes]:
    """The ledger files as committed at ``ref`` (paths relative to the cwd)."""
    names = git("ls-tree", "--name-only", ref, f"{LEDGER}/").splitlines()
    out: dict[str, bytes] = {}
    for path in names:
        blob = subprocess.run(
            ["git", "show", f"{ref}:./{path}"], capture_output=True, check=True
        ).stdout
        out[Path(path).name] = blob
    if not out:
        raise RuntimeError(f"no committed ledger found under {LEDGER}/ at {ref}")
    return out


def working_ledger(root: Path = LEDGER) -> dict[str, bytes]:
    """Every entry of the ledger directory. A subdirectory appears as ``name/`` (empty
    content) so that the verifier can reject it: ``git add`` would commit it unchecked."""
    if not root.exists():
        return {}
    return {
        (p.name if p.is_file() else f"{p.name}/"): (p.read_bytes() if p.is_file() else b"")
        for p in sorted(root.iterdir())
    }


RECORD_SUFFIXES = (".jsonl", ".csv", ".json")


def _expected_name(name: str) -> bool:
    """Only record files and the test marker may be committed. Anything else, notably
    the ``<file>.tmp`` left by an interrupted atomic write, is rejected."""
    return name == TEST_MARKER or (
        "/" not in name and not name.startswith(".") and name.endswith(RECORD_SUFFIXES)
    )


def _jsonl_problems(name: str, data: bytes) -> list[str]:
    if not data:
        return []
    if not data.endswith(b"\n"):
        return [f"{name}: last line is not newline-terminated (truncated write)"]
    probs: list[str] = []
    rows = []
    for i, line in enumerate(data.decode().splitlines(), 1):
        if not line.strip():
            probs.append(f"{name}:{i}: blank line")
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            probs.append(f"{name}:{i}: invalid JSON ({exc.msg})")
    key = UNIQUE_KEYS.get(name)
    if key and not probs:
        vals = [r[key] for r in rows]
        if len(set(vals)) != len(vals):
            probs.append(f"{name}: duplicate {key}")
        if vals != sorted(vals):
            probs.append(f"{name}: {key} not increasing")
    return probs


def _csv_problems(name: str, data: bytes) -> list[str]:
    if not data:
        return []
    if not data.endswith(b"\n"):
        return [f"{name}: last line is not newline-terminated (truncated write)"]
    rows = list(csv.reader(io.StringIO(data.decode())))
    if rows[0] != CANDLE_HEADER:
        return [f"{name}: unexpected header"]
    probs: list[str] = []
    times = []
    for i, r in enumerate(rows[1:], 2):
        if len(r) != len(CANDLE_HEADER):
            probs.append(f"{name}:{i}: {len(r)} fields")
            continue
        try:
            times.append(int(r[0]))
            [float(x) for x in r[1:6]]
        except ValueError:
            probs.append(f"{name}:{i}: unparseable values")
    if any(b <= a for a, b in itertools.pairwise(times)):
        probs.append(f"{name}: open_time_ms not strictly increasing (duplicate or disorder)")
    return probs


def ledger_problems(base: dict[str, bytes], current: dict[str, bytes]) -> list[str]:
    """Append-only + structural validity of ``current`` relative to committed ``base``."""
    probs: list[str] = []
    for name, old in base.items():
        new = current.get(name)
        if new is None:
            probs.append(f"{name}: deleted")
        elif name in IMMUTABLE and new != old:
            probs.append(f"{name}: immutable file changed")
        elif name not in REWRITABLE and name not in IMMUTABLE and not new.startswith(old):
            probs.append(f"{name}: existing records modified (not an append)")
    for name, data in current.items():
        if not _expected_name(name):
            probs.append(f"{name}: unexpected file in the ledger (e.g. a leftover temp file)")
        elif name.endswith(".jsonl"):
            probs += _jsonl_problems(name, data)
        elif name.endswith(".csv"):
            probs += _csv_problems(name, data)
        elif name.endswith(".json"):
            try:
                json.loads(data)
            except json.JSONDecodeError:
                probs.append(f"{name}: invalid JSON")
    return probs


def restore_ledger() -> None:
    git("checkout", "HEAD", "--", str(LEDGER))
    git("clean", "-fdq", "--", str(LEDGER))


def count_rows(files: dict[str, bytes]) -> dict[str, int]:
    return {n: d.count(b"\n") for n, d in files.items() if n.endswith((".jsonl", ".csv"))}


# --------------------------------------------------------------------------- preflight
def _code_checks(freeze: dict[str, Any], p: list[str]) -> bool:
    """Code under the frozen paths identical to the frozen commit, committed and on disk."""
    diff = subprocess.run(
        ["git", "diff", "--quiet", freeze["git_commit"], "--", *FROZEN_PATHS], check=False
    )
    if diff.returncode != 0:
        p.append("src/, config/ or pyproject.toml differ from the frozen commit")
    status = git("status", "--porcelain", "--", *FROZEN_PATHS, check=False)
    if status:
        p.append(f"uncommitted or untracked files under frozen paths: {status[:200]}")
    return diff.returncode == 0 and not status


def _package_checks(freeze: dict[str, Any], res: dict[str, Any], p: list[str]) -> None:
    """Recompute the fingerprint with the installed package (which must be this checkout)
    and confirm the safety gate is in PAPER mode with no live flag or credentials."""
    try:
        import cryptoquant  # noqa: PLC0415
        from cryptoquant.config import load_config  # noqa: PLC0415
        from cryptoquant.forward.frozen import fingerprint  # noqa: PLC0415
        from cryptoquant.safety import ExecutionMode, evaluate_safety  # noqa: PLC0415

        pkg = Path(cryptoquant.__file__).resolve()
        if Path("src").resolve() not in pkg.parents:
            p.append(f"installed cryptoquant is not this checkout ({pkg})")
        cfg = load_config()
        res["window_minutes"] = cfg.forward.max_execution_delay_minutes
        fp = fingerprint(cfg)["fingerprint"]
        res["computed_fingerprint"] = fp
        if fp != freeze["fingerprint"]:
            p.append("recomputed fingerprint differs from freeze.json")
        safety = evaluate_safety(cfg)
        res["safety_mode"] = safety.mode.value
        if safety.mode is not ExecutionMode.PAPER or not safety.trading_allowed:
            p.append(f"safety mode is {safety.mode.value}, not paper: {safety.reasons}")
        if cfg.env.live_trading_enabled or cfg.env.has_exchange_credentials:
            p.append("live trading flag or exchange credentials present")
    except Exception as exc:
        p.append(f"fingerprint/safety check failed: {type(exc).__name__}: {exc}")


def preflight(mode: str, branch: str, expected_fp: str, expected_commit: str) -> dict[str, Any]:
    """Every check that must pass before the frozen step may run. Never raises."""
    res: dict[str, Any] = {"ok": False, "problems": []}
    p: list[str] = res["problems"]
    marker = (LEDGER / TEST_MARKER).exists()
    if mode == "production" and (branch != PROD_BRANCH or marker):
        p.append(f"production mode needs branch {PROD_BRANCH} without {TEST_MARKER}")
    if mode == "test" and (branch != TEST_BRANCH or not marker):
        p.append(f"test mode needs branch {TEST_BRANCH} with {TEST_MARKER}")
    freeze_path = LEDGER / "freeze.json"
    if not freeze_path.exists():
        p.append("freeze.json missing")
        return res
    freeze = json.loads(freeze_path.read_text())
    res["freeze_commit"] = freeze["git_commit"]
    res["freeze_fingerprint"] = freeze["fingerprint"]
    if freeze["git_commit"] != expected_commit:
        p.append(f"freeze commit {freeze['git_commit']} != pinned {expected_commit}")
    if freeze["fingerprint"] != expected_fp:
        p.append("freeze.json fingerprint != fingerprint pinned in the workflow")
    res["frozen_paths_identical"] = _code_checks(freeze, p)
    _package_checks(freeze, res, p)
    res["fingerprint_ok"] = "computed_fingerprint" in res and not any("fingerprint" in x for x in p)
    base_probs = ledger_problems({}, working_ledger())
    if base_probs:
        p.append(f"committed ledger invalid: {base_probs[:3]}")
    res["ok"] = not p
    return res


# --------------------------------------------------------------------------- step
def _parse_json_stdout(text: str) -> dict[str, Any] | None:
    try:
        out: dict[str, Any] = json.loads(text)
        return out
    except json.JSONDecodeError:
        start = text.find("{")
        if start >= 0:
            try:
                out = json.loads(text[start:])
                return out
            except json.JSONDecodeError:
                return None
    return None


def run_step(env: dict[str, str], kill_after_s: float | None = None) -> dict[str, Any]:
    t0 = now_ms()
    proc = subprocess.Popen(
        ["cryptoquant", "forward-step"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    killed = False
    try:
        out, err = proc.communicate(timeout=kill_after_s or ATTEMPT_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        killed = True
    t1 = now_ms()
    return {
        "started_ms": t0,
        "finished_ms": t1,
        "seconds": round((t1 - t0) / 1000, 1),
        "exit_code": proc.returncode,
        "killed": killed,
        "result": _parse_json_stdout(out),
        "stderr_tail": err[-1500:],
    }


def scenario_env(scenario: str, attempt: int, base: dict[str, str]) -> dict[str, str]:
    """Test-only fault injection (ignored in production by the caller)."""
    env = dict(base)
    bogus = "http://127.0.0.1:9"
    if scenario == "netfail" or (scenario == "netflaky" and attempt == 1):
        env.update(
            HTTPS_PROXY=bogus,
            HTTP_PROXY=bogus,
            https_proxy=bogus,
            http_proxy=bogus,
            ALL_PROXY=bogus,
            all_proxy=bogus,
        )
    if scenario == "fingerprint":
        override = Path("data/test_override.yaml")
        override.parent.mkdir(parents=True, exist_ok=True)
        override.write_text("indicators:\n  ema_slow: 201\n")
        env["CQ_CONFIG_OVERRIDE"] = str(override.resolve())
    return env


def _inject_before_preflight(scenario: str) -> str | None:
    """Test-only: make the preflight see a changed parameter or changed frozen source."""
    if scenario == "fingerprint":
        os.environ.update(scenario_env("fingerprint", 1, dict(os.environ)))
    if scenario == "tamper":
        target = "src/cryptoquant/forward/frozen.py"
        text = Path(target).read_text()
        marker = '"""The frozen rule.'
        Path(target).write_text(text.replace(marker, '"""TAMPERED. The frozen rule.', 1))
        return target
    return None


def summarise(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if not result:
        return None
    paper = result.get("paper", {})
    obs = paper.get("observation", {})
    stream = obs.get("stream", {})
    data = result.get("data", {})
    return {
        "status": result.get("status"),
        "decisions_appended": result.get("decisions_appended"),
        "events": result.get("events"),
        "h4": data.get("h4"),
        "m15": data.get("m15"),
        "rest_rejected_rows": data.get("rest_rejected_rows"),
        "clock": data.get("clock"),
        "order": paper.get("order"),
        "position_after": paper.get("position_after"),
        "equity_mark": paper.get("equity_mark"),
        "liquidity_ok": obs.get("liquidity_ok"),
        "liquidity_reasons": obs.get("liquidity_reasons"),
        "observation_error": obs.get("error"),
        "ws": {
            k: stream.get(k)
            for k in (
                "seconds",
                "connections",
                "messages",
                "invalid_messages",
                "connected_at_check",
                "book_gaps_detected",
                "book_corruptions_detected",
                "book_syncs",
            )
        },
    }


# --------------------------------------------------------------------------- metadata
def workflow_meta() -> dict[str, Any]:
    env = os.environ
    meta: dict[str, Any] = {
        "run_id": env.get("GITHUB_RUN_ID"),
        "run_attempt": env.get("GITHUB_RUN_ATTEMPT"),
        "run_number": env.get("GITHUB_RUN_NUMBER"),
        "event": env.get("GITHUB_EVENT_NAME"),
        "workflow_ref": env.get("GITHUB_WORKFLOW_REF"),
        "workflow_sha": env.get("GITHUB_SHA"),
        "schedule": env.get("FORWARD_SCHEDULE") or None,
        "runner": {
            "os": env.get("ImageOS"),
            "image": env.get("ImageVersion"),
            "arch": env.get("RUNNER_ARCH"),
            "python": sys.version.split()[0],
        },
    }
    repo, run_id = env.get("GITHUB_REPOSITORY"), env.get("GITHUB_RUN_ID")
    if repo and run_id:
        out = subprocess.run(
            [
                "gh",
                "api",
                f"repos/{repo}/actions/runs/{run_id}",
                "--jq",
                "{created_at, run_started_at}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0:
            with contextlib.suppress(json.JSONDecodeError):
                meta.update(json.loads(out.stdout))
    return meta


def _ms(ts: str | None) -> int | None:
    if not ts:
        return None
    return int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000)


def slot_close(ms: int) -> int:
    """The 4h close this run serves: the latest 4h boundary at or before ``ms``."""
    return ms - ms % H4_MS


# --------------------------------------------------------------------------- run
WEEK_MS = 7 * 86_400_000


def _weekly_due(event: str | None, slot: int, mode: str, ops: list[dict[str, Any]]) -> bool:
    """Weekly report on the Monday 00:00 UTC slot. If that run was dropped or failed, the
    next scheduled run catches up: due whenever no report was produced in the last
    7 days (also true for the first run after launch)."""
    if event != "schedule":
        return False
    d = datetime.fromtimestamp(slot / 1000, UTC)
    if d.weekday() == 0 and d.hour == 0:
        return True
    done = [
        int(o["slot_close_ms"])
        for o in ops
        if o.get("mode") == mode and o.get("weekly_report") and not o.get("report_errors")
    ]
    return not done or slot - max(done) >= WEEK_MS


def write_reports(ledger_ok: bool) -> list[str]:
    errors: list[str] = []
    if not ledger_ok:
        return ["ledger invalid: reports skipped"]
    r = subprocess.run(
        ["cryptoquant", "forward-report"], capture_output=True, text=True, check=False
    )
    if r.returncode != 0:
        errors.append(f"forward-report failed: {r.stderr[-500:]}")
    try:
        Path("docs/FORWARD_OPS_REPORT.md").write_text(ops_report(LEDGER))
    except Exception as exc:
        errors.append(f"ops-report failed: {exc}")
    return errors


def commit_and_push(branch: str, message: str) -> dict[str, Any]:
    paths = [str(LEDGER)] + [p for p in REPORT_FILES if Path(p).exists()]
    git("add", "--", *paths)
    if not git("diff", "--cached", "--name-only"):
        return {"pushed": False, "reason": "nothing to commit"}
    git(
        "-c",
        "user.name=github-actions[bot]",
        "-c",
        "user.email=41898282+github-actions[bot]@users.noreply.github.com",
        "commit",
        "-q",
        "-m",
        message,
    )
    parent = git("rev-parse", "HEAD~1")
    last = ""
    for i in range(4):
        out = subprocess.run(
            ["git", "push", "origin", f"HEAD:refs/heads/{branch}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if out.returncode == 0:
            return {"pushed": True, "commit": git("rev-parse", "HEAD"), "tries": i + 1}
        last = out.stderr.strip()[-300:]
        fetch = subprocess.run(
            ["git", "fetch", "-q", "origin", branch], capture_output=True, text=True, check=False
        )
        if fetch.returncode == 0 and git("rev-parse", "FETCH_HEAD") != parent:
            # The branch moved under us. Never force, never auto-merge ledger files.
            return {"pushed": False, "reason": "remote branch moved; not forcing", "error": last}
        time.sleep(2 ** (i + 1))
    return {"pushed": False, "reason": "push failed", "error": last}


def _attempt_loop(scenario: str, base: dict[str, bytes]) -> tuple[str, list[dict[str, Any]]]:
    """Run the frozen step up to ATTEMPTS times. A fingerprint refusal (exit 3) stops at
    once. After a failed attempt the ledger is checked and, if a killed write left it
    invalid, restored to the committed state before the next attempt."""
    env = dict(os.environ)
    attempts: list[dict[str, Any]] = []
    status = "failed"
    for k in range(1, ATTEMPTS + 1):
        kill = 40.0 if scenario == "interrupt" and k == 1 else None
        a = run_step(scenario_env(scenario, k, env), kill_after_s=kill)
        a["attempt"] = k
        res = a.pop("result")
        a["summary"] = summarise(res)
        attempts.append(a)
        if a["exit_code"] == 3:
            return "refused", attempts
        if a["exit_code"] == 0 and res and res.get("status") == "ok":
            status = "ok"
            if scenario == "duplicate" and k == 1:
                continue  # run again at once: it must append nothing new
            return status, attempts
        probs = ledger_problems(base, working_ledger())
        if probs:
            restore_ledger()
            a["restored_after"] = probs[:5]
        if k < ATTEMPTS:
            time.sleep(RETRY_WAIT_S)
    return status, attempts


def _probe(scenario: str) -> dict[str, Any]:
    """Test-only: run the frozen step on a tampered setup; it must refuse by itself."""
    a = run_step(scenario_env(scenario, 1, dict(os.environ)))
    a["attempt"] = f"{scenario}-probe"
    a["summary"] = summarise(a.pop("result"))
    return a


def _base_row(args: argparse.Namespace, started: int, scenario: str) -> dict[str, Any]:
    meta = workflow_meta()
    slot = slot_close(started)
    row: dict[str, Any] = {
        "type": "workflow_run",
        "mode": args.mode,
        "ledger_branch": args.branch,
        "scenario": scenario,
        "script_started_ms": started,
        "slot_close_ms": slot,
        "slot_close": iso(slot),
        **meta,
    }
    prev = [
        o
        for o in _jsonl(LEDGER, "ops.jsonl")
        if o.get("type") == "workflow_run" and o.get("mode") == args.mode
    ]
    if prev:
        gap = (slot - max(int(o["slot_close_ms"]) for o in prev)) // H4_MS - 1
        row["missed_slots_since_last_run"] = max(int(gap), 0)
    created = _ms(meta.get("created_at"))
    if created is not None and meta.get("event") == "schedule":
        row["schedule_lag_s"] = round((created - slot - SLOT_OFFSET_MS) / 1000, 1)
    return row


def _timing(row: dict[str, Any], attempts: list[dict[str, Any]], window_min: int) -> None:
    real = [a for a in attempts if isinstance(a.get("attempt"), int)]
    if real:
        row["step_started_ms"] = real[0]["started_ms"]
        row["step_finished_ms"] = real[-1]["finished_ms"]
        row["execution_delay_s"] = round((real[0]["started_ms"] - row["slot_close_ms"]) / 1000, 1)
    start = row.get("step_started_ms", row["script_started_ms"])
    row["late"] = (start - row["slot_close_ms"]) > window_min * 60_000


def _outputs(row: dict[str, Any]) -> None:
    missed = int(row.get("missed_slots_since_last_run", 0))
    out_path = os.environ.get("GITHUB_OUTPUT")
    if out_path:
        with open(out_path, "a") as fh:
            fh.write(f"missed={missed}\nstatus={row['status']}\nlate={str(row['late']).lower()}\n")
    if missed:
        print(
            f"::warning::{missed} scheduled slot(s) had no run since the previous run",
            file=sys.stderr,
        )
    if row["late"]:
        print(
            "::warning::execution started more than the allowed delay after the 4h "
            "close; the frozen step rejects any order for that decision",
            file=sys.stderr,
        )


def _inject_after_step(scenario: str) -> None:
    """Test-only ledger faults applied after a successful step (mode test only)."""
    if scenario == "corrupt":  # truncated write
        with (LEDGER / "runs.jsonl").open("a") as fh:
            fh.write('{"truncated": ')
    elif scenario == "tmpleft":  # runner killed inside write_json_atomic
        (LEDGER / "paper_state.json.tmp").write_text('{"cash": ')
    elif scenario == "rewrite":  # alter an already committed record
        lines = (LEDGER / "runs.jsonl").read_text().splitlines(keepends=True)
        lines[0] = lines[0].replace('"status":"ok"', '"status":"edited"', 1)
        (LEDGER / "runs.jsonl").write_text("".join(lines))


def run(args: argparse.Namespace) -> int:
    started = now_ms()
    mode = args.mode
    scenario = args.scenario if mode == "test" else "none"
    row = _base_row(args, started, scenario)
    base = committed_ledger()
    tampered = _inject_before_preflight(scenario)
    pre = preflight(mode, args.branch, args.expected_fingerprint, args.expected_commit)
    row["preflight"] = pre
    status = "refused"
    attempts: list[dict[str, Any]] = []
    if pre["ok"]:
        status, attempts = _attempt_loop(scenario, base)
    if scenario in ("fingerprint", "tamper"):
        attempts.append(_probe(scenario))
    if tampered:
        git("checkout", "HEAD", "--", tampered)  # undo the injected source edit
    if status == "ok":
        _inject_after_step(scenario)
    row["attempts"] = attempts
    _timing(row, attempts, int(pre.get("window_minutes", 60)))
    probs = ledger_problems(base, working_ledger())
    if probs:
        restore_ledger()
        row["discarded"] = probs[:10]
        status = "discarded_invalid"
    row["rows_appended"] = {
        k: v - count_rows(base).get(k, 0) for k, v in count_rows(working_ledger()).items()
    }
    row["weekly_report"] = (
        bool(args.report)
        or scenario == "report"
        or _weekly_due(row.get("event"), row["slot_close_ms"], mode, _jsonl(LEDGER, "ops.jsonl"))
    )
    if row["weekly_report"]:
        row["report_errors"] = write_reports(status != "discarded_invalid")
    row.update(
        status=status,
        script_finished_ms=now_ms(),
        provenance="test" if mode == "test" else "forward",
    )
    with (LEDGER / "ops.jsonl").open("a") as fh:
        fh.write(json.dumps(row, sort_keys=True, separators=(",", ":"), default=str) + "\n")
    final = ledger_problems(base, working_ledger())
    if final:  # never push an invalid ledger, whatever happened above
        restore_ledger()
        print(f"::error::ledger invalid after run: {final}", file=sys.stderr)
        return 1
    if scenario == "pushfail":  # every push fails while fetch still works
        git("remote", "set-url", "--push", "origin", "file:///nonexistent/forward-remote.git")
    push = commit_and_push(
        args.branch,
        f"forward[{mode}]: {row['slot_close']} slot, {status} "
        f"(run {row.get('run_id')}/{row.get('run_attempt')})",
    )
    _summary(row, push)
    _outputs(row)
    print(json.dumps({"status": status, "push": push, "late": row["late"]}, default=str))
    if not push.get("pushed"):
        print(f"::error::ledger not pushed: {push}", file=sys.stderr)
        return 1
    return {"ok": 0, "refused": 3}.get(status, 1)


def _summary(row: dict[str, Any], push: dict[str, Any]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    lines = [
        f"### Forward step ({row['mode']}): {row['status']}",
        "",
        f"- Slot (4h close): {row['slot_close']}; late: {row['late']}; "
        f"execution delay: {row.get('execution_delay_s')} s; "
        f"schedule lag: {row.get('schedule_lag_s')} s",
        f"- Fingerprint ok: {row['preflight'].get('fingerprint_ok')}; frozen paths identical: "
        f"{row['preflight'].get('frozen_paths_identical')}; problems: "
        f"{row['preflight']['problems'] or 'none'}",
        f"- Attempts: {[(a['attempt'], a['exit_code'], a['seconds']) for a in row['attempts']]}",
        f"- Rows appended: {row['rows_appended']}",
        f"- Pushed: {push}",
    ]
    for a in row["attempts"]:
        s = a.get("summary") or {}
        lines.append(
            f"- Attempt {a['attempt']}: decisions +{s.get('decisions_appended')}, "
            f"order {s.get('order')}, liquidity ok {s.get('liquidity_ok')}, "
            f"ws {s.get('ws')}"
        )
    text = "\n".join(lines) + "\n"
    if path:
        with open(path, "a") as fh:
            fh.write(text)
            if row.get("weekly_report"):
                for rep in REPORT_FILES:
                    if Path(rep).exists():
                        fh.write("\n" + Path(rep).read_text())
    print(text)


# --------------------------------------------------------------------------- ops report
def _jsonl(root: Path, name: str) -> list[dict[str, Any]]:
    p = root / name
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def slot_coverage(ops: list[dict[str, Any]], until_ms: int, window_ms: int) -> dict[str, Any]:
    """Expected 4h slots from the first recorded workflow run to ``until_ms``, and which
    were served by a successful, timely run. Missed slots are reported, never filled."""
    runs = [o for o in ops if o.get("type") == "workflow_run"]
    if not runs:
        return {"expected": 0, "timely": 0, "late_only": 0, "missed": [], "failed_runs": 0}
    first = min(int(o["slot_close_ms"]) for o in runs)
    last = slot_close(until_ms)
    slots = list(range(first, last + 1, H4_MS))
    timely, late = set(), set()
    for o in runs:
        if o.get("status") != "ok":
            continue
        s = int(o["slot_close_ms"])
        start = o.get("step_started_ms")
        if start is not None and int(start) - s <= window_ms:
            timely.add(s)
        else:
            late.add(s)
    missed = [iso(s) for s in slots if s not in timely and s not in late]
    return {
        "expected": len(slots),
        "timely": len(timely),
        "late_only": len(late - timely),
        "missed": missed,
        "failed_runs": sum(1 for o in runs if o.get("status") != "ok"),
    }


def ops_report(root: Path, until_ms: int | None = None, window_minutes: int = 60) -> str:
    until = until_ms if until_ms is not None else now_ms()
    ops = _jsonl(root, "ops.jsonl")
    runs = [o for o in ops if o.get("type") == "workflow_run"]
    decisions = _jsonl(root, "decisions.jsonl")
    fills = _jsonl(root, "fills.jsonl")
    step_runs = _jsonl(root, "runs.jsonl")
    cov = slot_coverage(ops, until, window_minutes * 60_000)
    status = Counter(o.get("status") for o in runs)
    secs = sorted(
        float(a["seconds"])
        for o in runs
        for a in o.get("attempts", [])
        if isinstance(a.get("attempt"), int) and a.get("exit_code") == 0
    )
    lags = [float(o["schedule_lag_s"]) for o in runs if o.get("schedule_lag_s") is not None]
    fp_ok = sum(1 for o in runs if o.get("preflight", {}).get("fingerprint_ok"))
    acts = Counter(d["action"] for d in decisions)
    filled = [f for f in fills if f["status"] == "filled"]
    rejected = Counter(
        r.split(":")[0] for f in fills if f["status"] == "rejected" for r in f["reasons"]
    )
    data_flags: Counter[str] = Counter()
    for r in step_runs:
        for tf in ("h4", "m15"):
            d = r.get("data", {}).get(tf) or {}
            for k in ("gaps", "revisions"):
                data_flags[f"{tf}_{k}"] += int(d.get(k) or 0)
            data_flags[f"{tf}_stale_runs"] += int(bool(d.get("stale")))
    obs = [r["paper"]["observation"] for r in step_runs if "paper" in r]
    ws_err = sum(1 for o in obs if o.get("error"))
    veto = sum(1 for o in obs if not o.get("liquidity_ok"))
    lines = [
        "# Forward experiment - operations report",
        "",
        f"Generated {iso(until)} from `forward_ledger/` by `ops/forward_ci.py`. Performance, "
        "benchmarks and execution accuracy are in [FORWARD_REPORT.md](FORWARD_REPORT.md).",
        "",
        "## Executions",
        "",
        f"- 4h slots since the first recorded run: {cov['expected']}; served by a timely "
        f"successful run: {cov['timely']}; only late: {cov['late_only']}; "
        f"missed: {len(cov['missed'])}",
        f"- Workflow runs by status: {dict(status) or 'none'}",
        f"- Step duration (s): median {secs[len(secs) // 2] if secs else '-'}, "
        f"max {secs[-1] if secs else '-'}",
        f"- Schedule lag behind :05 (s): median "
        f"{sorted(lags)[len(lags) // 2] if lags else '-'}, max {max(lags) if lags else '-'}",
        f"- Fingerprint verified in {fp_ok} of {len(runs)} runs",
    ]
    if cov["missed"]:
        lines.append(f"- Missed slots (latest 20): {', '.join(cov['missed'][-20:])}")
    lines += [
        "",
        "## Signals and paper orders",
        "",
        f"- Decisions recorded: {len(decisions)} {dict(acts)}",
        f"- Paper fills: {len(filled)} "
        f"({', '.join(f['kind'] + ' ' + str(iso(f['executed_at_ms'])) for f in filled) or '-'})",
        f"- Rejected paper orders: {sum(rejected.values())} {dict(rejected) or ''}",
        "",
        "## Data coverage",
        "",
        f"- Step runs: {len(step_runs)}; data flags: {dict(data_flags)}",
        f"- Book observations: {len(obs)}; observation errors {ws_err}; liquidity vetoes {veto}",
        "",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- cli
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="forward_ci")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=["production", "test"], required=True)
    r.add_argument("--branch", required=True)
    r.add_argument("--expected-fingerprint", required=True)
    r.add_argument("--expected-commit", required=True)
    r.add_argument("--scenario", default="none")
    r.add_argument("--report", action="store_true")
    sub.add_parser("verify")
    rep = sub.add_parser("ops-report")
    rep.add_argument("--out", default="docs/FORWARD_OPS_REPORT.md")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        return run(a)
    if a.cmd == "verify":
        probs = ledger_problems(committed_ledger(), working_ledger())
        print(json.dumps({"ok": not probs, "problems": probs}))
        return 0 if not probs else 1
    Path(a.out).write_text(ops_report(LEDGER))
    return 0


if __name__ == "__main__":
    sys.exit(main())
