"""Phase 6 forward-validation machinery, on synthetic data (no network)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cryptoquant.config import AppConfig
from cryptoquant.core.timeutils import Timeframe
from cryptoquant.core.types import Candle
from cryptoquant.forward.frozen import H4, M15, ema_state, fingerprint, state_on_15m
from cryptoquant.forward.ledger import Ledger
from cryptoquant.forward.report import build, render
from cryptoquant.forward.step import ForwardStep, Observation, PaperState
from cryptoquant.indicators import core as ind_core
from cryptoquant.indicators.frames import candles_to_frame

DAY = 86_400_000
T0 = 1_700_006_400_000 - (1_700_006_400_000 % H4.ms)  # a 4h boundary
WARM = 60  # 4h warm-up bars in these tests
FSTART = T0 + WARM * H4.ms


def small_cfg(cfg: AppConfig) -> AppConfig:
    ind = cfg.indicators.model_copy(update={"ema_fast": 3, "ema_slow": 8})
    return cfg.model_copy(update={"indicators": ind})


def price_at(t_ms: int) -> float:
    """Falls during the warm-up, rises for 2 days after the forward start, then falls."""
    x = (t_ms - FSTART) / DAY
    if x < 0:
        return 30_000.0 - 50.0 * x  # x<0: price above 30k, falling into the start
    if x < 2:
        return 30_000.0 + 1_500.0 * x
    return 33_000.0 - 1_500.0 * (x - 2)


def make_15m(start: int, end: int) -> list[Candle]:
    out = []
    for t in range(start, end, M15.ms):
        o, c = price_at(t), price_at(t + M15.ms)
        out.append(
            Candle(
                "binance",
                "BTC/USDT",
                M15,
                t,
                o,
                max(o, c) + 1,
                min(o, c) - 1,
                c,
                1.0,
                taker_buy_base_volume=0.5,
            )
        )
    return out


def make_4h(start: int, end: int) -> list[Candle]:
    out = []
    for t in range(start, end, H4.ms):
        sub = make_15m(t, t + H4.ms)
        out.append(
            Candle(
                "binance",
                "BTC/USDT",
                H4,
                t,
                sub[0].open,
                max(s.high for s in sub),
                min(s.low for s in sub),
                sub[-1].close,
                16.0,
                taker_buy_base_volume=8.0,
            )
        )
    return out


class FakeSource:
    def __init__(self) -> None:
        self.calls = 0

    def closed_candles(self, tf: Timeframe, start_ms: int, end_ms: int) -> list[Candle]:
        self.calls += 1
        end = end_ms + tf.ms
        return make_4h(start_ms, end) if tf is H4 else make_15m(start_ms, end)

    def rejected_rows(self) -> list[dict[str, Any]]:
        return []

    def clock(self) -> dict[str, Any] | None:
        return {"offset_ms": 3, "round_trip_ms": 40}


class FakeObserver:
    def __init__(self, ok: bool = True, slip_bps: float = 0.0) -> None:
        self.ok = ok
        self.slip = slip_bps
        self.now = FSTART
        self.calls: list[float] = []

    def observe(self, quote_notional: float) -> Observation:
        self.calls.append(quote_notional)
        mid = price_at(self.now)
        est = {
            "avg_price": mid * (1 + self.slip / 1e4),
            "mid": mid,
            "half_spread_bps": 0.001,
            "impact_bps": 0.0,
        }
        ex = {**est, "avg_price": mid * (1 - self.slip / 1e4)}
        v = {
            "ok": self.ok,
            "reasons": [] if self.ok else ["volatile_book"],
            "entry": est,
            "exit": ex,
        }
        return Observation(
            verdict=v,
            stream={
                "connections": 1,
                "messages": 900,
                "invalid_messages": 0,
                "connected_at_check": True,
                "book_gaps_detected": 0,
                "book_corruptions_detected": 0,
            },
        )


def setup(tmp_path: Path, cfg: AppConfig) -> Ledger:
    ledger = Ledger(tmp_path / "ledger")
    fp = fingerprint(cfg)
    ledger.write_json_atomic(
        "freeze.json",
        {
            **fp,
            "forward_start_ms": FSTART,
            "warmup_start_ms": T0,
            "frozen_at_ms": FSTART - 1,
            "strategy": "ema_4h_crossover",
            "strategy_version": "forward-1",
            "git_commit": "test",
        },
    )
    return ledger


def run_at(cfg: AppConfig, ledger: Ledger, obs: FakeObserver, now: int) -> dict[str, Any]:
    obs.now = now
    res = ForwardStep(cfg, ledger, FakeSource(), obs).process(now)
    assert res.status == "ok", res.run
    return res.run


def test_fingerprint_detects_parameter_change(cfg: AppConfig) -> None:
    a = fingerprint(cfg)
    assert a == fingerprint(cfg)
    b = fingerprint(small_cfg(cfg))
    assert a["code_sha256"] == b["code_sha256"]
    assert a["fingerprint"] != b["fingerprint"]
    fee = cfg.costs.model_copy(update={"taker_fee_bps": 7.5})
    assert fingerprint(cfg.model_copy(update={"costs": fee}))["fingerprint"] != a["fingerprint"]


def test_ema_state_is_ema_fast_above_slow(cfg: AppConfig) -> None:
    h4 = candles_to_frame(make_4h(T0, FSTART + 10 * H4.ms))
    st = ema_state(h4, cfg.indicators.model_copy(update={"ema_fast": 3, "ema_slow": 8}))
    fast = ind_core.ema(h4["close"], 3).to_numpy()
    slow = ind_core.ema(h4["close"], 8).to_numpy()
    want = np.where(np.isfinite(fast) & np.isfinite(slow), fast > slow, False)
    assert (st["state"].to_numpy() == want).all()
    assert (st["close_time_ms"] - st["open_time_ms"] == H4.ms).all()


def test_state_on_15m_uses_only_closed_forward_bars() -> None:
    states = pd.DataFrame(
        {
            "open_time_ms": [FSTART - H4.ms, FSTART, FSTART + H4.ms],
            "close_time_ms": [FSTART, FSTART + H4.ms, FSTART + 2 * H4.ms],
            "state": [True, True, False],
        }
    )
    m15 = pd.DataFrame({"open_time_ms": np.arange(FSTART, FSTART + 3 * H4.ms, M15.ms)})
    s = state_on_15m(m15, states, FSTART)
    per_bar = H4.ms // M15.ms
    # The pre-forward True bar is ignored; bar 0 closes at FSTART+4h, seen by the 15m bar
    # that closes then (index per_bar-1), not before.
    assert not s[: per_bar - 1].any()
    assert s[per_bar - 1 : 2 * per_bar - 1].all()
    assert not s[2 * per_bar - 1 :].any()


def test_step_is_idempotent_and_records_every_decision(tmp_path: Path, cfg: AppConfig) -> None:
    c = small_cfg(cfg)
    ledger = setup(tmp_path, c)
    obs = FakeObserver()
    now = FSTART + 3 * H4.ms + 5 * 60_000
    run_at(c, ledger, obs, now)
    d1 = ledger.read_jsonl("decisions.jsonl")
    n4, n15 = len(ledger.read_candles(H4)), len(ledger.read_candles(M15))
    run_at(c, ledger, obs, now)
    assert ledger.read_jsonl("decisions.jsonl") == d1
    assert len(ledger.read_candles(H4)) == n4 and len(ledger.read_candles(M15)) == n15
    assert len(d1) == 3  # three closed forward 4h bars, including NO TRADE rows
    assert {r["provenance"] for r in ledger.read_candles(H4)} == {"warmup", "forward"}
    assert all(r["provenance"] == "forward" for r in ledger.read_candles(M15))
    assert all(r["open_time_ms"] >= FSTART for r in ledger.read_candles(M15))
    fills = ledger.read_jsonl("fills.jsonl")
    assert sum(f["status"] == "filled" for f in fills) <= 1


def walk(c: AppConfig, ledger: Ledger, obs: FakeObserver, bars: int, lag_min: int = 5) -> None:
    for k in range(1, bars + 1):
        run_at(c, ledger, obs, FSTART + k * H4.ms + lag_min * 60_000)


def test_paper_round_trip_and_report(tmp_path: Path, cfg: AppConfig) -> None:
    c = small_cfg(cfg)
    ledger = setup(tmp_path, c)
    walk(c, ledger, FakeObserver(slip_bps=1.0), 30)
    acts = [d["action"] for d in ledger.read_jsonl("decisions.jsonl")]
    assert "enter" in acts and "exit" in acts and "no_trade" in acts
    fills = [f for f in ledger.read_jsonl("fills.jsonl") if f["status"] == "filled"]
    assert [f["kind"] for f in fills][:2] == ["entry", "exit"]
    en = fills[0]
    assert en["simulated"] is True
    assert en["fill_price"] > en["book_avg_price"]  # latency is adverse
    assert en["quote_total"] == pytest.approx(en["gross_quote"] * 1.001)
    state = PaperState.from_dict(ledger.read_json("paper_state.json") or {})
    assert not state.long
    rep = build(c, ledger, FSTART + 31 * H4.ms)
    sig, pap = rep["results"]["signal_ledger"], rep["results"]["paper_ledger"]
    assert sig["completed_trades"] >= 1 and pap["completed_trades"] >= 1
    assert rep["results"]["no_trade"]["equity"]["net_return"] == 0.0
    assert rep["evaluation"]["verdict"] == "IN PROGRESS"
    assert rep["execution_accuracy"]["fills"]
    text = render(rep)
    assert "Nothing here is evidence of profitability" in text
    assert "buy_and_hold" in text


def test_late_run_rejects_then_enters_on_next_timely_bar(tmp_path: Path, cfg: AppConfig) -> None:
    c = small_cfg(cfg)
    ledger = setup(tmp_path, c)
    obs = FakeObserver()
    walk(c, ledger, obs, 3)
    enter = next(d for d in ledger.read_jsonl("decisions.jsonl") if d["action"] == "enter")
    # No timely run happened? Rebuild the scenario: a fresh ledger with a late first run.
    ledger2 = setup(tmp_path / "late", c)
    k = (enter["decision_at_ms"] - FSTART) // H4.ms
    run_at(c, ledger2, obs, FSTART + k * H4.ms + 2 * 3_600_000)  # 2h late > 60 min
    f = ledger2.read_jsonl("fills.jsonl")
    assert f[-1]["status"] == "rejected" and "no_run_within_delay" in f[-1]["reasons"]
    run_at(c, ledger2, obs, FSTART + (k + 1) * H4.ms + 300_000)
    f = ledger2.read_jsonl("fills.jsonl")
    assert f[-1]["status"] == "filled" and f[-1]["kind"] == "entry"


def test_liquidity_veto_blocks_entry(tmp_path: Path, cfg: AppConfig) -> None:
    c = small_cfg(cfg)
    ledger = setup(tmp_path, c)
    walk(c, ledger, FakeObserver(ok=False), 6)
    fills = ledger.read_jsonl("fills.jsonl")
    assert fills and all(f["status"] == "rejected" for f in fills)
    assert all("liquidity_veto" in f["reasons"] for f in fills)
    assert fills[0]["liquidity_reasons"] == ["volatile_book"]


def test_fingerprint_mismatch_refuses(tmp_path: Path, cfg: AppConfig) -> None:
    c = small_cfg(cfg)
    ledger = setup(tmp_path, c)
    res = ForwardStep(cfg, ledger, FakeSource(), FakeObserver()).process(FSTART + H4.ms)
    assert res.status == "refused_fingerprint" and res.exit_code == 3
    assert not ledger.read_jsonl("decisions.jsonl")


def test_kill_switch_blocks_paper_orders_but_records_decisions(
    tmp_path: Path, cfg: AppConfig
) -> None:
    c = small_cfg(cfg)
    ledger = setup(tmp_path, c)
    c.paths.kill_switch_path.parent.mkdir(parents=True, exist_ok=True)
    c.paths.kill_switch_path.write_text("test")
    walk(c, ledger, FakeObserver(), 6)
    assert ledger.read_jsonl("decisions.jsonl")
    fills = ledger.read_jsonl("fills.jsonl")
    assert fills and all("safety_not_paper" in f["reasons"] for f in fills)


def test_crash_after_fill_is_recovered_without_duplicate(tmp_path: Path, cfg: AppConfig) -> None:
    c = small_cfg(cfg)
    ledger = setup(tmp_path, c)
    obs = FakeObserver()
    eq0 = c.account.initial_capital / c.account.mxn_per_quote
    for k in range(1, 31):
        now = FSTART + k * H4.ms + 5 * 60_000
        before = ledger.read_json("paper_state.json")
        run_at(c, ledger, obs, now)
        if any(f["status"] == "filled" for f in ledger.read_jsonl("fills.jsonl")):
            break
    # Crash right after the entry fill was appended: the saved state is the pre-fill one.
    ledger.write_json_atomic(
        "paper_state.json", before or PaperState.initial(eq0, FSTART).to_dict()
    )
    run_at(c, ledger, obs, now + 60_000)
    state = PaperState.from_dict(ledger.read_json("paper_state.json") or {})
    assert state.long and state.last_fill_id == 1
    fills = ledger.read_jsonl("fills.jsonl")
    assert sum(f["status"] == "filled" for f in fills) == 1
    assert any(e["type"] == "state_recovered" for e in ledger.read_jsonl("events.jsonl"))


def test_drawdown_halt_forces_exit_and_blocks_entries(tmp_path: Path, cfg: AppConfig) -> None:
    c = small_cfg(cfg)
    risk = c.risk.model_copy(update={"max_drawdown_pct": 3.0, "max_daily_loss_pct": 2.0})
    c = c.model_copy(update={"risk": risk})
    ledger = setup(tmp_path, c)
    walk(c, ledger, FakeObserver(), 30)
    state = PaperState.from_dict(ledger.read_json("paper_state.json") or {})
    fills = ledger.read_jsonl("fills.jsonl")
    assert state.risk.halted and not state.long
    assert [(f["kind"], f["status"], f["forced_by"]) for f in fills[:2]] == [
        ("entry", "filled", None),
        ("exit", "filled", "drawdown_halt"),
    ]
    assert any(e["type"] == "drawdown_halt" for e in ledger.read_jsonl("events.jsonl"))
    # Later entry signals (if any) are recorded as vetoed by the halt, never filled.
    assert all(f["status"] == "rejected" and "drawdown_halt" in f["reasons"] for f in fills[2:])


def test_no_stale_flag_before_the_forward_start(tmp_path: Path, cfg: AppConfig) -> None:
    c = small_cfg(cfg)
    ledger = setup(tmp_path, c)
    run = run_at(c, ledger, FakeObserver(), FSTART - 20 * 60_000)
    assert run["data"]["h4"]["stale"] is False and run["data"]["m15"]["stale"] is False
    assert run["decisions_appended"] == 0
    assert not ledger.read_jsonl("events.jsonl")
    assert not ledger.read_candles(M15)
