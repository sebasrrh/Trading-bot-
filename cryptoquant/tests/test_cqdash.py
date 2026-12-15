"""The read-only dashboard (cqdash/): parsing, normalisation, trade reconstruction,
metrics, record classification, sanitising, the HTTP surface, and read-only behaviour.

Forward data is synthetic and built in a temporary copy of the committed freeze snapshot
(cryptoquant/forward_ledger); the real ledgers are never written.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import shutil
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cqdash import analytics as an  # noqa: E402
from cqdash.bundle import build_bundle, clean  # noqa: E402
from cqdash.health import sanitize  # noqa: E402
from cqdash.records import Issue, load_records, parse_candles, parse_jsonl  # noqa: E402
from cqdash.server import Dashboard, make_handler  # noqa: E402
from cqdash.sources import (  # noqa: E402
    TEST_MARKER,
    SourceError,
    SourceRegistry,
    SourceSpec,
    parse_source,
)

from cryptoquant.config import load_config  # noqa: E402
from cryptoquant.forward.frozen import fingerprint  # noqa: E402

SNAPSHOT = ROOT / "forward_ledger"
H4 = 4 * 3_600_000
M15 = 900_000
CANDLE_HEADER = (
    "open_time_ms,open,high,low,close,volume,quote_volume,trade_count,"
    "taker_buy_base_volume,taker_buy_quote_volume,provenance\n"
)


@pytest.fixture(scope="module")
def cfg() -> Any:
    return load_config(env={"PAPER_TRADING": "true", "LIVE_TRADING_ENABLED": "false"})


# --------------------------------------------------------------------------- fixtures
def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def _fill(fid: int, kind: str, at: int, price: float, qty: float, *, status: str = "filled"):
    row: dict[str, Any] = {
        "fill_id": fid,
        "kind": kind,
        "decision_bar_open_ms": at - 60_000 - H4,
        "decision_at_ms": at - 60_000,
        "executed_at_ms": at,
        "delay_ms": 60_000,
        "forced_by": None,
        "status": status,
        "reasons": [] if status == "filled" else ["volatile_book: test"],
        "liquidity_reasons": [],
    }
    if status == "filled":
        gross = qty * price
        fee = gross * 0.001
        row.update(
            qty=qty,
            book_avg_price=price,
            book_mid=price,
            half_spread_bps=0.1,
            impact_bps=0.0,
            latency_bps=1.0,
            fill_price=price,
            gross_quote=gross,
            fee_quote=fee,
            quote_total=gross + fee if kind == "entry" else gross - fee,
        )
    return row


def make_forward_ledger(dst: Path, *, test_marker: bool = False) -> dict[str, Any]:
    """Freeze snapshot + 3 synthetic forward days: decisions, two paper round trips
    (one closed with a gain, one still open), one rejected order and workflow runs."""
    shutil.copytree(SNAPSHOT, dst)
    freeze = json.loads((dst / "freeze.json").read_text())
    fstart = int(freeze["forward_start_ms"])
    last_close = float((dst / "candles_4h.csv").read_text().strip().splitlines()[-1].split(",")[4])
    m15_lines, h4_lines, px = [], [], last_close
    for b in range(18):
        bar_open = fstart + b * H4
        o = px
        hi = lo = px
        for k in range(16):
            t = bar_open + k * M15
            op = px
            px = px * (1 + 0.0004 * (1 if (b * 16 + k) % 5 else -2))
            hi, lo = max(hi, op, px), min(lo, op, px)
            m15_lines.append(
                f"{t},{op:.2f},{max(op, px):.2f},{min(op, px):.2f},{px:.2f},1.0,{px:.2f},10,0.5,"
                f"{px / 2:.2f},forward\n"
            )
        h4_lines.append(
            f"{bar_open},{o:.2f},{hi:.2f},{lo:.2f},{px:.2f},16.0,{px * 16:.2f},160,8.0,"
            f"{px * 8:.2f},forward\n"
        )
    with (dst / "candles_4h.csv").open("a") as f:
        f.writelines(h4_lines)
    (dst / "candles_15m.csv").write_text(CANDLE_HEADER + "".join(m15_lines))

    def open_px(t: int) -> float:
        for line in m15_lines:
            if int(line.split(",")[0]) == t:
                return float(line.split(",")[1])
        raise KeyError(t)

    decisions = []
    for b in range(17):
        bar_open = fstart + b * H4
        delay = 90 * 60_000 if b == 3 else 30_000  # one decision recorded after the window
        decisions.append(
            {
                "bar_open_ms": bar_open,
                "decision_at_ms": bar_open + H4,
                "recorded_at_ms": bar_open + H4 + delay,
                "record_delay_ms": delay,
                "close": 100.0,
                "ema_fast": 101.0,
                "ema_slow": 100.0,
                "state_long": True,
                "action": "hold_long",
                "provenance": "forward",
            }
        )
    q = 0.0002
    t1, t2, t3, t4 = fstart + H4, fstart + 3 * H4, fstart + 4 * H4, fstart + 5 * H4
    fills = [
        _fill(1, "entry", t1, open_px(t1), q),
        _fill(2, "exit", t2, open_px(t2), q),
        _fill(3, "entry", t3, 0.0, 0.0, status="rejected"),
        _fill(4, "entry", t4, open_px(t4), q),
    ]
    (dst / "decisions.jsonl").write_text(_jsonl(decisions))
    (dst / "fills.jsonl").write_text(_jsonl(fills))
    mode = "test" if test_marker else "production"
    ops = [
        {
            "type": "workflow_run",
            "mode": mode,
            "status": "ok",
            "slot_close_ms": fstart + b * H4,
            "event": "schedule",
            "run_id": 100 + b,
            "run_attempt": 1,
            "script_finished_ms": fstart + b * H4 + 120_000,
            "step_started_ms": fstart + b * H4 + 60_000,
            "execution_delay_s": 60,
            "late": False,
            "preflight": {
                "ok": True,
                "fingerprint_ok": True,
                "problems": [],
                "computed_fingerprint": freeze["fingerprint"],
            },
            "attempts": [{"attempt": 1, "exit_code": 0, "stderr_tail": ""}],
        }
        for b in range(1, 18)
    ]
    ops[5]["status"] = "failed"
    ops[5]["attempts"] = [
        {
            "attempt": 1,
            "exit_code": 1,
            "stderr_tail": "push https://user:ghp_ABCDEFGHIJKLMNOPQRSTUVWX@github.com/x "
            "token=abc123",
        }
    ]
    (dst / "ops.jsonl").write_text(_jsonl(ops))
    if test_marker:
        (dst / TEST_MARKER).write_text("")
    return {"fstart": fstart, "fills": fills, "end": fstart + 18 * H4}


def snap_of(root: Path, expect: str = "snapshot", sid: str = "fx") -> tuple[SourceRegistry, Any]:
    reg = SourceRegistry(ROOT, [SourceSpec(sid, "dir", str(root), "fixture", expect)])
    return reg, reg.snapshot(sid)


def tree_digest(root: Path) -> dict[str, tuple[str, int]]:
    return {
        p.name: (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(root.iterdir())
    }


# --------------------------------------------------------------------------- parsing
def test_parse_jsonl_reports_every_bad_row_and_keeps_the_good_ones() -> None:
    good = {
        "bar_open_ms": 1,
        "decision_at_ms": 2,
        "recorded_at_ms": 3,
        "record_delay_ms": 1,
        "close": 1.0,
        "ema_fast": 1.0,
        "ema_slow": 1.0,
        "state_long": False,
        "action": "no_trade",
    }
    lines = [
        json.dumps(good),
        "{not json",
        json.dumps({k: v for k, v in good.items() if k != "close"}),  # missing field
        json.dumps(good | {"bar_open_ms": 5, "close": "1.0"}),  # wrong type
        json.dumps(good | {"bar_open_ms": 6, "close": True}),  # bool is no number
        json.dumps(good | {"bar_open_ms": 7, "action": "buy_more"}),  # bad enum
        json.dumps(good),  # duplicate key
        json.dumps(good | {"bar_open_ms": 8}).replace('"ema_slow": 1.0', '"ema_slow": NaN'),
    ]
    data = ("\n".join(lines) + "\n").encode()
    issues: list[Issue] = []
    rows, stats = parse_jsonl("decisions.jsonl", data, issues)
    assert [r["bar_open_ms"] for r in rows] == [1]
    assert stats["lines"] == 8 and stats["valid"] == 1 and stats["duplicates"] == 1
    assert stats["invalid"] == 6
    assert {i.line for i in issues} >= {2, 3, 4, 5, 6, 7, 8}
    assert all(i.file == "decisions.jsonl" for i in issues)


def test_truncated_last_line_is_an_error_and_not_parsed() -> None:
    issues: list[Issue] = []
    rows, _ = parse_jsonl("events.jsonl", b'{"at_ms": 1, "type": "a"}\n{"at_ms": 2, "ty', issues)
    assert [r["at_ms"] for r in rows] == [1]
    assert any("newline" in i.message and i.severity == "error" for i in issues)


def test_parse_candles_flags_missing_columns_duplicates_and_disorder() -> None:
    issues: list[Issue] = []
    parse_candles("candles_4h.csv", b"open_time_ms,open\n1,2\n", issues)
    assert any("missing columns" in i.message for i in issues)
    issues = []
    body = CANDLE_HEADER + "".join(f"{t},1,2,0.5,1.5,1,1,1,1,1,warmup\n" for t in (0, H4, H4, 0))
    _, stats = parse_candles("candles_4h.csv", body.encode(), issues)
    assert stats["duplicates"] >= 1
    assert any("order" in i.message for i in issues)


def test_empty_ledger_loads_without_records(tmp_path: Path, cfg: Any) -> None:
    (tmp_path / "decisions.jsonl").write_text("")
    rec = load_records(tmp_path)
    assert rec.decisions == [] and rec.fills == [] and rec.freeze is None
    assert rec.ledger_class == "unknown"
    _, snap = snap_of(tmp_path)
    b = build_bundle(snap, cfg, int(time.time() * 1000), None)
    assert b["available"] is True
    assert b["health"]["state"]["label"] == "NO FREEZE"
    assert b["forward"]["available"] is False
    assert b["signals"] == []
    json.dumps(b, allow_nan=False)


def test_clean_drops_private_keys_and_non_finite_values() -> None:
    import numpy as np  # noqa: PLC0415

    out = clean(
        {
            "a": float("nan"),
            "_line": 3,
            "b": np.float64(1.5),
            "c": (np.int64(2),),
            "d": float("inf"),
            "e": np.bool_(True),
        }
    )
    assert out == {"a": None, "b": 1.5, "c": [2], "d": None, "e": True}


# --------------------------------------------------------------------------- metrics
def _t(i: int, net: float, cost: float = 10.0, status: str = "closed") -> dict[str, Any]:
    return {
        "id": f"T{i}",
        "status": status,
        "entry_time_ms": i * 100,
        "exit_time_ms": i * 100 + 50,
        "net_pnl": net if status == "closed" else None,
        "gross_pnl": net + 0.02,
        "fees": 0.02,
        "return_pct": net / cost * 100,
        "unrealized_net_pnl": 0.5,
    }


def test_trade_metrics_definitions() -> None:
    trades = [
        _t(1, 2.0),
        _t(2, -1.0),
        _t(3, -0.5),
        _t(4, 0.0),
        _t(5, 3.0),
        _t(6, 1.0),
        _t(7, 0, status="open"),
    ]
    m = an.trade_metrics(trades)
    assert m["trades"] == 7 and m["open"] == 1 and m["closed"] == 6
    assert (m["wins"], m["losses"], m["breakeven"]) == (3, 2, 1)
    assert m["win_rate_pct"] == pytest.approx(50.0)
    assert m["net_pnl"] == pytest.approx(4.5)
    assert m["gross_pnl"] == pytest.approx(4.5 + 6 * 0.02)
    assert m["fees"] == pytest.approx(0.12)
    assert m["profit_factor"] == pytest.approx(6.0 / 1.5)
    assert m["expectancy_quote"] == pytest.approx(4.5 / 6)
    assert m["avg_win"] == pytest.approx(2.0) and m["avg_loss"] == pytest.approx(-0.75)
    assert m["payoff_ratio"] == pytest.approx(2.0 / 0.75)
    assert m["largest_win"] == 3.0 and m["largest_loss"] == -1.0
    assert m["max_consecutive_wins"] == 2 and m["max_consecutive_losses"] == 2
    assert m["current_streak"] == {"kind": "win", "length": 2}
    assert m["unrealized_net_pnl"] == pytest.approx(0.5)
    assert m["cumulative_win_rate"][-1][1] == pytest.approx(50.0)


def test_profit_factor_is_undefined_without_losses_and_metrics_na_without_trades() -> None:
    m = an.trade_metrics([_t(1, 1.0)])
    assert m["profit_factor"] is None and "no losing" in m["profit_factor_note"]
    e = an.trade_metrics([])
    assert e["win_rate_pct"] is None and e["net_pnl"] is None and e["profit_factor"] is None
    assert e["avg_return_pct"] is None and e["current_streak"] is None
    o = an.trade_metrics([_t(1, 0, status="open")])
    assert o["closed"] == 0 and o["win_rate_pct"] is None


def test_drawdown_counts_the_initial_equity_as_a_peak() -> None:
    pts = [[0, 9.0], [H4, 12.0], [2 * H4, 9.0], [3 * H4, 11.0]]
    em = an.equity_metrics(pts, 10.0, 0, 4 * H4, [])
    assert em["max_drawdown_pct"] == pytest.approx(-25.0)
    assert em["current_drawdown_pct"] == pytest.approx((11 / 12 - 1) * 100)
    assert em["net_return_pct"] == pytest.approx(10.0)
    assert em["exposure_pct"] == 0.0
    first = an.equity_metrics([[0, 9.0]], 10.0, 0, H4, [])
    assert first["max_drawdown_pct"] == pytest.approx(-10.0)
    assert an.equity_metrics([], 10.0, 0, H4, []) == {"available": False}


def test_period_pnl_assigns_a_midnight_mark_to_the_previous_day() -> None:
    day = 86_400_000
    pts = [[day + H4, 11.0], [2 * day, 12.0], [2 * day + H4, 10.0]]
    daily = an.period_pnl(pts, 10.0, "day")
    assert daily == [[day, pytest.approx(2.0)], [2 * day, pytest.approx(-2.0)]]


def test_paper_trades_pair_fills_and_never_invent_an_exit() -> None:
    fills = [
        _fill(1, "entry", 1000, 100.0, 0.1),
        _fill(2, "exit", 5000, 110.0, 0.1),
        _fill(3, "entry", 9000, 0, 0, status="rejected"),
        _fill(4, "entry", 9500, 120.0, 0.1),
    ]
    issues: list[dict[str, Any]] = []
    tr = an.paper_trades(fills, None, issues)
    assert [t["id"] for t in tr] == ["P-0001", "P-0004"]
    c, o = tr
    assert c["status"] == "closed"
    assert c["net_pnl"] == pytest.approx(fills[1]["quote_total"] - fills[0]["quote_total"])
    assert c["fees"] == pytest.approx(fills[0]["fee_quote"] + fills[1]["fee_quote"])
    assert c["gross_pnl"] == pytest.approx(0.1 * 10.0)
    assert c["return_pct"] == pytest.approx(c["net_pnl"] / fills[0]["quote_total"] * 100)
    assert c["holding_ms"] == 4000
    assert o["status"] == "open" and o["exit_time_ms"] is None and o["exit_price"] is None
    assert o["net_pnl"] is None and o["unrealized_net_pnl"] is None  # no mark without data
    assert issues == []
    bad: list[dict[str, Any]] = []
    an.paper_trades([_fill(1, "exit", 1000, 100.0, 0.1)], None, bad)
    assert bad and "no open entry" in bad[0]["message"]


def test_js_metrics_match_python(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    trades = [
        _t(1, 2.0),
        _t(2, -1.0),
        _t(3, -0.5),
        _t(4, 0.0),
        _t(5, 3.0),
        _t(6, 1.0),
        _t(7, 0, status="open"),
    ]
    pts = [[0, 9.0], [H4, 12.0], [2 * H4, 9.0], [3 * H4, 11.0]]
    script = tmp_path / "run.mjs"
    mod = (ROOT / "cqdash" / "static" / "metrics.js").as_uri()
    script.write_text(
        f"import {{ tradeMetrics, drawdown }} from {json.dumps(mod)};\n"
        f"const m = tradeMetrics({json.dumps(trades)});\n"
        f"const d = drawdown({json.dumps(pts)}, 10);\n"
        "console.log(JSON.stringify({ m, d }));\n"
    )
    out = json.loads(
        subprocess.run([node, str(script)], capture_output=True, check=True, text=True).stdout
    )
    py = an.trade_metrics(trades)
    for k in (
        "trades",
        "open",
        "closed",
        "wins",
        "losses",
        "breakeven",
        "win_rate_pct",
        "net_pnl",
        "gross_pnl",
        "fees",
        "profit_factor",
        "avg_return_pct",
        "expectancy_quote",
        "avg_win",
        "avg_loss",
        "payoff_ratio",
        "largest_win",
        "largest_loss",
        "max_consecutive_wins",
        "max_consecutive_losses",
        "current_streak",
    ):
        assert (
            out["m"][k] == pytest.approx(py[k])
            if isinstance(py[k], float)
            else out["m"][k] == py[k]
        ), k
    assert out["d"]["max_drawdown_pct"] == pytest.approx(-25.0)


# --------------------------------------------------------------------------- bundle
def test_bundle_on_synthetic_forward_ledger(tmp_path: Path, cfg: Any) -> None:
    root = tmp_path / "ledger"
    fx = make_forward_ledger(root)
    _, snap = snap_of(root, "production")
    b = build_bundle(snap, cfg, fx["end"] + H4, fingerprint(cfg)["fingerprint"])
    json.dumps(b, allow_nan=False)
    assert b["compute_errors"] == {}
    assert b["ledger_class"] == "forward"
    assert b["forward"]["available"] is True
    paper = b["forward"]["ledgers"]["paper"]
    ids = [t["id"] for t in paper["trades"]]
    assert ids == ["P-0001", "P-0004"]
    closed, open_ = paper["trades"]
    f = fx["fills"]
    assert closed["record_class"] == "forward"
    assert (
        closed["entry_price"] == f[0]["fill_price"] and closed["exit_price"] == f[1]["fill_price"]
    )
    assert closed["entry_time_ms"] == f[0]["executed_at_ms"]
    assert closed["net_pnl"] == pytest.approx(f[1]["quote_total"] - f[0]["quote_total"])
    assert open_["status"] == "open" and open_["exit_time_ms"] is None
    assert open_["unrealized_net_pnl"] is not None  # marked by the frozen paper_result
    assert paper["metrics"]["closed"] == 1 and paper["metrics"]["open"] == 1
    # signals are distinct from trades and carry their validity
    assert len(b["signals"]) == 17
    assert sum(s["validity"] == "expired" for s in b["signals"]) == 1
    assert all(s["record_class"] == "forward" for s in b["signals"])
    assert [r["fill_id"] for r in b["rejected_orders"]] == [3]
    # the historical reconstruction is labelled and ends before the forward window
    hist = b["historical"]
    assert hist["available"] is True
    assert hist["end_ms"] <= fx["fstart"]
    assert all(t["record_class"] == "historical" for t in hist["ledgers"]["signal"]["trades"])
    assert all(s["validity"] == "reconstructed" for s in hist["signals"])
    # the signal ledger is the frozen simulation, not a separate source of truth
    sig = b["forward"]["ledgers"]["signal"]
    assert sig["equity"] and sig["equity"][0][0] >= fx["fstart"]
    # health: one failed run, its stderr sanitised; fingerprint matches the freeze
    hl = b["health"]
    assert hl["workflow_runs"]["not_ok"] == 1
    blob = json.dumps(hl)
    assert "ghp_ABCDEFGHIJKLMNOPQRSTUVWX" not in blob and "abc123" not in blob
    assert hl["fingerprint"]["dashboard_matches_freeze"] is True
    assert {a["item"]: a["available"] for a in b["availability"]}["SHORT trades"] is False


def test_test_marker_classifies_records_as_test_despite_forward_provenance(
    tmp_path: Path, cfg: Any
) -> None:
    root = tmp_path / "ledger"
    fx = make_forward_ledger(root, test_marker=True)
    assert '"provenance": "forward"' in (root / "decisions.jsonl").read_text()
    _, snap = snap_of(root, "test")
    b = build_bundle(snap, cfg, fx["end"] + H4, None)
    assert b["ledger_class"] == "test"
    assert b["health"]["state"]["label"] == "TEST LEDGER"
    assert {s["record_class"] for s in b["signals"]} == {"test"}
    assert {t["record_class"] for t in b["forward"]["ledgers"]["paper"]["trades"]} == {"test"}


def test_production_source_with_test_marker_is_misconfigured(tmp_path: Path, cfg: Any) -> None:
    root = tmp_path / "ledger"
    fx = make_forward_ledger(root)
    (root / TEST_MARKER).write_text("")
    _, snap = snap_of(root, "production")
    rec = load_records(snap.root)
    assert rec.ledger_class == "test"
    b = build_bundle(snap, cfg, fx["end"] + H4, None)
    assert b["health"]["state"]["label"] == "TEST LEDGER"  # never treated as forward evidence


def test_freeze_snapshot_is_not_started_and_has_no_forward_figures(cfg: Any) -> None:
    _, snap = snap_of(SNAPSHOT, "production")
    b = build_bundle(snap, cfg, int(time.time() * 1000), None)
    assert b["health"]["state"]["label"] == "NOT STARTED"
    assert b["forward"]["available"] is False
    assert b["forward"]["ledgers"]["paper"]["trades"] == []
    assert b["forward"]["ledgers"]["paper"]["metrics"]["win_rate_pct"] is None
    assert b["historical"]["available"] is True


def test_duplicate_candles_are_refused_not_repaired(tmp_path: Path, cfg: Any) -> None:
    root = tmp_path / "ledger"
    shutil.copytree(SNAPSHOT, root)
    lines = (root / "candles_4h.csv").read_text().splitlines(keepends=True)
    (root / "candles_4h.csv").write_text("".join([*lines, lines[-1]]))
    _, snap = snap_of(root)
    b = build_bundle(snap, cfg, int(time.time() * 1000), None)
    issues = b["health"]["integrity"]["record_issues"]
    assert any("frozen candle loader refused" in i["message"] for i in issues)
    assert b["historical"]["available"] is False


# --------------------------------------------------------------------------- sanitising
def test_sanitize_redacts_urls_tokens_and_assignments() -> None:
    s = sanitize(
        "ping https://hc-ping.com/abcd-1234?x=1 failed; ghp_0123456789abcdefghijABCD; "
        "Authorization: Bearer-xyz; api_key=SECRETVALUE; xoxb-1234567890-abc"
    )
    assert "abcd-1234" not in s and "hc-ping.com/[redacted]" in s
    assert "ghp_0123456789abcdefghijABCD" not in s
    assert "SECRETVALUE" not in s and "Bearer-xyz" not in s and "xoxb-1234567890" not in s
    assert len(sanitize("x" * 5000, 100)) == 101


# --------------------------------------------------------------------------- sources
def test_parse_source_validation() -> None:
    s = parse_source("prod=git:origin/forward-ledger@production")
    assert (s.id, s.kind, s.target, s.expect) == (
        "prod",
        "git",
        "origin/forward-ledger",
        "production",
    )
    for bad in (
        "nope",
        "x=svn:foo",
        "x=git:a..b",
        "x=git:-rf",
        "bad id=dir:/tmp",
        "x=dir:/tmp@live",
    ):
        with pytest.raises(SourceError):
            parse_source(bad)


def test_dir_snapshot_is_a_read_only_copy(tmp_path: Path) -> None:
    root = tmp_path / "ledger"
    shutil.copytree(SNAPSHOT, root)
    (root / "notes.txt").write_text("ignored")
    reg, snap = snap_of(root)
    assert snap.root is not None and snap.root != root
    assert "notes.txt" not in snap.files
    for p in snap.root.iterdir():
        assert p.stat().st_mode & 0o222 == 0, p
    assert snap.root.stat().st_mode & 0o222 == 0
    assert reg.snapshot("fx") is snap  # cached while the signature is unchanged
    (root / "runs.jsonl").write_text((root / "runs.jsonl").read_text() + "")
    with (root / "events.jsonl").open("w") as f:
        f.write('{"at_ms": 1, "type": "x"}\n')
    snap2 = reg.snapshot("fx")
    assert snap2.signature != snap.signature and not snap.root.exists()
    reg.close()


def test_git_source_reads_a_ref_without_touching_the_worktree(tmp_path: Path, cfg: Any) -> None:
    repo = tmp_path / "repo"
    led = repo / "cryptoquant" / "forward_ledger"
    led.parent.mkdir(parents=True)
    shutil.copytree(SNAPSHOT, led)
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "HOME": str(tmp_path),
    }

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], cwd=repo, check=True, capture_output=True, text=True, env=env
        ).stdout

    git("init", "-q", "-b", "main")
    git("add", ".")
    git("commit", "-q", "-m", "freeze")
    git("branch", "ledger")
    head = git("rev-parse", "HEAD").strip()
    before = git("status", "--porcelain")
    reg = SourceRegistry(repo, [parse_source("p=git:ledger@production")])
    snap = reg.snapshot("p")
    assert snap.available and snap.commit == head and snap.commit_subject == "freeze"
    assert set(snap.files) == {p.name for p in led.iterdir()}
    b = build_bundle(snap, cfg, int(time.time() * 1000), None)
    assert b["health"]["state"]["label"] == "NOT STARTED"
    assert git("status", "--porcelain") == before
    assert git("rev-parse", "HEAD").strip() == head
    missing = SourceRegistry(repo, [parse_source("q=git:nope@production")]).snapshot("q")
    assert not missing.available and missing.error
    reg.close()


# --------------------------------------------------------------------------- HTTP + read-only
@pytest.fixture
def server(tmp_path: Path, cfg: Any):
    root = tmp_path / "ledger"
    fx = make_forward_ledger(root)
    reg = SourceRegistry(ROOT, [SourceSpec("fx", "dir", str(root), "fixture", "production")])
    app = Dashboard(reg, cfg, fingerprint(cfg)["fingerprint"])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app, {"127.0.0.1", "localhost"}))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv.server_address[1], root, fx
    srv.shutdown()
    srv.server_close()
    reg.close()


def _req(
    port: int, method: str, path: str, host: str = "127.0.0.1"
) -> tuple[int, dict[str, str], bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, headers={"Host": host})
    r = c.getresponse()
    body = r.read()
    c.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, body


def test_http_surface_is_get_only_and_validated(server) -> None:
    port, _, _ = server
    st, hd, body = _req(port, "GET", "/")
    assert st == 200 and b"app.js" in body
    assert "script-src 'self'" in hd["content-security-policy"]
    assert hd["x-content-type-options"] == "nosniff"
    for m in ("POST", "PUT", "DELETE", "PATCH"):
        assert _req(port, m, "/api/v1/bundle?source=fx")[0] == 405
    assert _req(port, "GET", "/", host="evil.example")[0] == 403
    assert _req(port, "GET", "/api/v1/bundle?source=nope")[0] == 400
    assert _req(port, "GET", "/api/v1/bundle")[0] == 400
    assert _req(port, "GET", "/static/../sources.py")[0] == 404
    assert _req(port, "GET", "/static/does-not-exist.js")[0] == 404
    st, hd, body = _req(port, "GET", "/api/v1/sources")
    assert st == 200 and json.loads(body)["sources"][0]["id"] == "fx"
    assert hd["cache-control"] == "no-store"


def test_serving_the_dashboard_never_modifies_the_ledger(server) -> None:
    port, root, _ = server
    before = tree_digest(root)
    st, _, body = _req(port, "GET", "/api/v1/bundle?source=fx")
    assert st == 200
    b = json.loads(body)
    assert b["forward"]["available"] is True
    assert _req(port, "GET", "/api/v1/meta?source=fx")[0] == 200
    _req(port, "POST", "/api/v1/bundle?source=fx")
    _req(port, "HEAD", "/api/v1/bundle?source=fx")
    assert tree_digest(root) == before
    assert sorted(p.name for p in root.iterdir()) == sorted(before)


def test_no_dashboard_module_opens_files_for_writing_outside_its_temp_copy() -> None:
    """Static guard: the only write calls in cqdash target the snapshot temp directory."""
    writes = []
    for p in (ROOT / "cqdash").glob("*.py"):
        for n, line in enumerate(p.read_text().splitlines(), 1):
            if any(
                k in line
                for k in (
                    "write_text(",
                    "write_bytes(",
                    'open("w',
                    "open('w",
                    "os.remove",
                    "unlink(",
                    ".rename(",
                    "shutil.move",
                )
            ):
                writes.append((p.name, n, line.strip()))
    assert writes == [("sources.py", n, s) for (_, n, s) in writes if "(root / " in s], writes
