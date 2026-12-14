from __future__ import annotations

from collections.abc import Callable

import pytest

from cryptoquant.config import AppConfig
from cryptoquant.core.errors import LiveTradingBlockedError, TradingHaltedError
from cryptoquant.safety import (
    LIVE_CONFIRMATION_PHRASE,
    LIVE_EXECUTION_IMPLEMENTED,
    ExecutionMode,
    OrderGuard,
    engage_kill_switch,
    evaluate_safety,
    release_kill_switch,
)

FULL_LIVE_ENV = {
    "PAPER_TRADING": "false",
    "LIVE_TRADING_ENABLED": "true",
    "LIVE_TRADING_CONFIRMATION": LIVE_CONFIRMATION_PHRASE,
    "BINANCE_API_KEY": "key-aaaaaaaa",
    "BINANCE_API_SECRET": "secret-bbbbbbbb",
}


def test_default_is_paper_and_allowed(cfg: AppConfig) -> None:
    status = evaluate_safety(cfg)
    assert status.mode is ExecutionMode.PAPER
    assert status.trading_allowed
    OrderGuard(cfg).check_paper_order()


def test_live_implementation_flag_is_off() -> None:
    assert LIVE_EXECUTION_IMPLEMENTED is False


def test_live_mode_halts_even_with_every_flag_set(make_config: Callable[..., AppConfig]) -> None:
    cfg = make_config(**FULL_LIVE_ENV)
    status = evaluate_safety(cfg)
    assert status.mode is ExecutionMode.HALTED
    assert not status.trading_allowed
    assert any("not implemented" in r for r in status.reasons)
    with pytest.raises(LiveTradingBlockedError):
        OrderGuard(cfg).check_live_order(LIVE_CONFIRMATION_PHRASE)
    with pytest.raises(TradingHaltedError):
        OrderGuard(cfg).check_paper_order()


def test_live_order_blocked_in_paper_mode(cfg: AppConfig) -> None:
    with pytest.raises(LiveTradingBlockedError):
        OrderGuard(cfg).check_live_order(LIVE_CONFIRMATION_PHRASE)


@pytest.mark.parametrize(
    "env",
    [
        {"PAPER_TRADING": "true", "LIVE_TRADING_ENABLED": "true"},
        {"PAPER_TRADING": "false", "LIVE_TRADING_ENABLED": "false"},
    ],
)
def test_ambiguous_flags_halt(make_config: Callable[..., AppConfig], env: dict[str, str]) -> None:
    status = evaluate_safety(make_config(**env))
    assert status.mode is ExecutionMode.HALTED
    assert not status.trading_allowed


def test_wrong_confirmation_reported(make_config: Callable[..., AppConfig]) -> None:
    env = dict(FULL_LIVE_ENV, LIVE_TRADING_CONFIRMATION="yes")
    status = evaluate_safety(make_config(**env))
    assert any("CONFIRMATION" in r for r in status.reasons)


def test_credentials_in_paper_mode_warn(make_config: Callable[..., AppConfig]) -> None:
    status = evaluate_safety(make_config(BINANCE_API_KEY="k" * 10))
    assert status.trading_allowed
    assert status.warnings


def test_kill_switch_halts_and_persists(cfg: AppConfig) -> None:
    guard = OrderGuard(cfg)
    engage_kill_switch(cfg, "test drawdown breach")
    status = evaluate_safety(cfg)
    assert status.mode is ExecutionMode.HALTED
    assert "test drawdown breach" in status.reasons[0]
    with pytest.raises(TradingHaltedError):
        guard.check_paper_order()  # guard re-evaluates on every order
    assert release_kill_switch(cfg) is True
    guard.check_paper_order()
    assert release_kill_switch(cfg) is False


def test_corrupt_kill_switch_still_halts(cfg: AppConfig) -> None:
    path = cfg.paths.kill_switch_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json")
    assert not evaluate_safety(cfg).trading_allowed
