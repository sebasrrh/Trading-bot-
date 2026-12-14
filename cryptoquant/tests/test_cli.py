from __future__ import annotations

import json
from pathlib import Path

import pytest

from cryptoquant.cli import main


@pytest.fixture(autouse=True)
def _isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in (
        "PAPER_TRADING",
        "LIVE_TRADING_ENABLED",
        "BINANCE_API_KEY",
        "BINANCE_API_SECRET",
        "CQ_CONFIG_FILE",
        "CQ_CONFIG_OVERRIDE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("CQ_DATA_DIR", str(tmp_path / "data"))


def test_safety_status_paper(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["safety-status"]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "paper"


def test_init_db(tmp_path: Path) -> None:
    assert main(["init-db"]) == 0
    assert (tmp_path / "data" / "cryptoquant.db").exists()


def test_kill_and_release(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["kill", "--reason", "manual test"]) == 0
    assert main(["safety-status"]) == 2
    assert main(["release-kill"]) == 1  # requires explicit acknowledgement
    assert main(["release-kill", "--i-have-reviewed-the-cause"]) == 0
    assert main(["safety-status"]) == 0


def test_show_config_masks_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("BINANCE_API_KEY", "abcdefghijkl")
    assert main(["show-config"]) == 0
    assert "abcdefghijkl" not in capsys.readouterr().out


def test_bad_env_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PAPER_TRADING", "perhaps")
    assert main(["safety-status"]) == 1
