from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from cryptoquant.config import AppConfig, load_config


@pytest.fixture
def make_config(tmp_path: Path) -> Callable[..., AppConfig]:
    """Load the real default.yaml with an isolated environment and data dir."""

    def _make(**env: str) -> AppConfig:
        base = {"CQ_DATA_DIR": str(tmp_path / "data")}
        base.update(env)
        return load_config(env=base)

    return _make


@pytest.fixture
def cfg(make_config: Callable[..., AppConfig]) -> AppConfig:
    return make_config()
