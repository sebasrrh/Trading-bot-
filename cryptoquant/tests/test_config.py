from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from cryptoquant.config import DEFAULT_CONFIG_PATH, AppConfig, load_config, parse_bool
from cryptoquant.core.errors import ConfigError
from cryptoquant.core.timeutils import Timeframe


def _write_override(tmp_path: Path, data: dict[str, object]) -> str:
    p = tmp_path / "override.yaml"
    p.write_text(yaml.safe_dump(data))
    return str(p)


def test_defaults_are_paper_only(cfg: AppConfig) -> None:
    assert cfg.env.paper_trading is True
    assert cfg.env.live_trading_enabled is False
    assert cfg.market.symbol == "BTC/USDT"
    assert cfg.market.market_type == "spot"
    assert cfg.market.decision_timeframe is Timeframe.M15
    assert cfg.risk.leverage == 1
    assert cfg.risk.allow_short is False


def test_capital_conversion(cfg: AppConfig) -> None:
    assert cfg.account.initial_capital == 500
    assert cfg.account.initial_capital_quote == pytest.approx(500 / cfg.account.mxn_per_quote)


def test_data_dir_and_db_url_resolved(cfg: AppConfig, tmp_path: Path) -> None:
    assert cfg.paths.data_dir == (tmp_path / "data").resolve()
    assert cfg.database.url.endswith(f"{(tmp_path / 'data').resolve().as_posix()}/cryptoquant.db")
    assert "{data_dir}" not in cfg.database.url


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("risk", "leverage", 2),
        ("risk", "allow_short", True),
        ("risk", "allow_averaging_down", True),
        ("risk", "allow_martingale", True),
        ("risk", "allow_size_up_to_exchange_minimum", True),
        ("risk", "risk_per_trade_pct", 5.0),
        ("market", "market_type", "futures"),
    ],
)
def test_safety_invariants_cannot_be_overridden(
    tmp_path: Path, section: str, key: str, value: object
) -> None:
    override = _write_override(tmp_path, {section: {key: value}})
    with pytest.raises(ConfigError):
        load_config(env={"CQ_CONFIG_OVERRIDE": override, "CQ_DATA_DIR": str(tmp_path)})


def test_unknown_keys_rejected(tmp_path: Path) -> None:
    override = _write_override(tmp_path, {"risk": {"risk_per_trade_pc": 0.5}})
    with pytest.raises(ConfigError):
        load_config(env={"CQ_CONFIG_OVERRIDE": override, "CQ_DATA_DIR": str(tmp_path)})


@pytest.mark.parametrize(
    "data",
    [
        {"providers": {"coinglass": {"enabled": True, "api_key": "x"}}},
        {"news": {"anthropic_api_key": "x"}},
        {"execution": {"paper_trading": False}},
        {"live_trading_enabled": True},
    ],
)
def test_secrets_and_mode_flags_rejected_in_yaml(tmp_path: Path, data: dict[str, object]) -> None:
    override = _write_override(tmp_path, data)
    with pytest.raises(ConfigError):
        load_config(env={"CQ_CONFIG_OVERRIDE": override, "CQ_DATA_DIR": str(tmp_path)})


def test_embargo_shorter_than_label_horizon_rejected(tmp_path: Path) -> None:
    override = _write_override(tmp_path, {"ml": {"label_horizon_bars": 16, "embargo_bars": 4}})
    with pytest.raises(ConfigError, match="leakage"):
        load_config(env={"CQ_CONFIG_OVERRIDE": override, "CQ_DATA_DIR": str(tmp_path)})


def test_invalid_orderbook_depth_rejected(tmp_path: Path) -> None:
    override = _write_override(tmp_path, {"data": {"orderbook_depth_levels": 7}})
    with pytest.raises(ConfigError):
        load_config(env={"CQ_CONFIG_OVERRIDE": override, "CQ_DATA_DIR": str(tmp_path)})


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("true", True), ("FALSE", False), ("1", True), ("off", False), (None, True), ("", True)],
)
def test_parse_bool(raw: str | None, expected: bool) -> None:
    assert parse_bool("X", raw, True) is expected


def test_malformed_bool_env_fails_closed(make_config: Callable[..., AppConfig]) -> None:
    with pytest.raises(ConfigError):
        make_config(PAPER_TRADING="maybe")
    with pytest.raises(ConfigError):
        make_config(LIVE_TRADING_ENABLED="ture")


def test_secrets_masked_in_dump(make_config: Callable[..., AppConfig]) -> None:
    cfg = make_config(BINANCE_API_KEY="abcdef123456", COINGLASS_API_KEY="zzzzzz999999")
    dumped = str(cfg.model_dump(mode="json"))
    assert "abcdef123456" not in dumped
    assert "zzzzzz999999" not in dumped
    assert cfg.env.has_exchange_credentials is False  # secret missing


def test_default_yaml_has_no_secret_like_keys() -> None:
    text = DEFAULT_CONFIG_PATH.read_text().lower()
    for fragment in ("api_key", "secret", "password"):
        assert fragment not in text.replace("secrets and", "")
