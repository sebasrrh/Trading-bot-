"""Command-line entry point: ``cryptoquant <command>`` or ``python -m cryptoquant``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence

from cryptoquant import __version__
from cryptoquant.config import AppConfig, load_config
from cryptoquant.core.errors import ConfigError
from cryptoquant.db.session import create_db_engine, init_db
from cryptoquant.logging_setup import setup_logging
from cryptoquant.safety import engage_kill_switch, evaluate_safety, release_kill_switch

log = logging.getLogger("cryptoquant.cli")


def _configure_logging(cfg: AppConfig) -> None:
    lc = cfg.logging
    setup_logging(
        lc.level,
        json_format=lc.json_format,
        log_file=(cfg.paths.data_dir / lc.file) if lc.file else None,
        max_bytes=lc.max_bytes,
        backup_count=lc.backup_count,
        secrets=cfg.env.secret_values(),
    )


def _cmd_show_config(cfg: AppConfig, _args: argparse.Namespace) -> int:
    # SecretStr fields serialise as '**********'.
    print(json.dumps(cfg.model_dump(mode="json", by_alias=True), indent=2))
    return 0


def _cmd_safety_status(cfg: AppConfig, _args: argparse.Namespace) -> int:
    status = evaluate_safety(cfg)
    print(
        json.dumps(
            {
                "mode": status.mode.value,
                "trading_allowed": status.trading_allowed,
                "reasons": list(status.reasons),
                "warnings": list(status.warnings),
            },
            indent=2,
        )
    )
    return 0 if status.trading_allowed else 2


def _cmd_init_db(cfg: AppConfig, _args: argparse.Namespace) -> int:
    engine = create_db_engine(cfg.database.url, echo=cfg.database.echo)
    init_db(engine)
    log.info("database initialised", extra={"url": engine.url.render_as_string()})
    print(f"database ready: {engine.url.render_as_string()}")
    return 0


def _cmd_kill(cfg: AppConfig, args: argparse.Namespace) -> int:
    engage_kill_switch(cfg, args.reason)
    print("kill switch engaged; all trading halted")
    return 0


def _cmd_release_kill(cfg: AppConfig, args: argparse.Namespace) -> int:
    if not args.i_have_reviewed_the_cause:
        print("refusing: pass --i-have-reviewed-the-cause", file=sys.stderr)
        return 1
    print("kill switch released" if release_kill_switch(cfg) else "kill switch was not engaged")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cryptoquant", description=__doc__)
    parser.add_argument("--config", help="YAML config file (default: config/default.yaml)")
    parser.add_argument("--version", action="version", version=f"cryptoquant {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("show-config", help="print the effective configuration (secrets masked)")
    sub.add_parser("safety-status", help="evaluate execution safety; exit 2 if halted")
    sub.add_parser("init-db", help="create database tables (idempotent)")
    kill = sub.add_parser("kill", help="engage the persistent kill switch")
    kill.add_argument("--reason", required=True)
    rel = sub.add_parser("release-kill", help="remove the kill switch")
    rel.add_argument("--i-have-reviewed-the-cause", action="store_true")
    return parser


_COMMANDS = {
    "show-config": _cmd_show_config,
    "safety-status": _cmd_safety_status,
    "init-db": _cmd_init_db,
    "kill": _cmd_kill,
    "release-kill": _cmd_release_kill,
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 1
    _configure_logging(cfg)
    return _COMMANDS[args.command](cfg, args)
