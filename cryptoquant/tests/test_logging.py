from __future__ import annotations

import json
import logging
from pathlib import Path

from cryptoquant.logging_setup import REDACTED, setup_logging


def test_json_lines_with_context_and_redaction(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "x.log"
    setup_logging("INFO", json_format=True, log_file=log_file, secrets=["supersecretvalue"])
    logging.getLogger("t").info(
        "key is supersecretvalue", extra={"symbol": "BTC/USDT", "token": "supersecretvalue"}
    )
    for h in logging.getLogger().handlers:
        h.flush()
    line = log_file.read_text().strip().splitlines()[-1]
    payload = json.loads(line)
    assert payload["symbol"] == "BTC/USDT"
    assert payload["level"] == "INFO"
    assert payload["ts"].endswith("+00:00")
    assert "supersecretvalue" not in line
    assert REDACTED in payload["msg"]


def test_setup_is_idempotent(tmp_path: Path) -> None:
    setup_logging("INFO", log_file=tmp_path / "a.log")
    setup_logging("INFO", log_file=tmp_path / "a.log")
    tagged = [h for h in logging.getLogger().handlers if getattr(h, "_cryptoquant_handler", False)]
    assert len(tagged) == 2  # stderr + file, not duplicated
