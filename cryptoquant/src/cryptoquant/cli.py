"""Command-line entry point: ``cryptoquant <command>`` or ``python -m cryptoquant``."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from collections.abc import Sequence
from typing import Any

from cryptoquant import __version__
from cryptoquant.config import AppConfig, load_config
from cryptoquant.core.errors import ConfigError
from cryptoquant.core.timeutils import Timeframe, ms_to_dt
from cryptoquant.db.session import create_db_engine, init_db, make_session_factory, session_scope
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


def _date_ms(value: str) -> int:
    from datetime import UTC, datetime

    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp() * 1000)


def _services(cfg: AppConfig) -> tuple[Any, Any, Any, Any]:
    from cryptoquant.data.archive import BinanceArchive
    from cryptoquant.data.binance import PublicMarketDataClient
    from cryptoquant.data.history import HistoryManager
    from cryptoquant.data.retry import RetryPolicy

    engine = create_db_engine(cfg.database.url, echo=cfg.database.echo)
    init_db(engine)
    factory = make_session_factory(engine)
    client = PublicMarketDataClient(cfg)
    r = cfg.data.rest
    archive = BinanceArchive(
        cfg.data.archive_base_url,
        cfg.paths.data_dir / "archive",
        policy=RetryPolicy(r.max_retries, r.backoff_base_seconds, r.backoff_max_seconds),
    )
    return factory, client, archive, HistoryManager(cfg, factory, client, archive)


def _timeframes(cfg: AppConfig, names: list[str] | None) -> list[Timeframe]:
    return [Timeframe(n) for n in names] if names else list(cfg.market.timeframes)


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _cmd_market_info(cfg: AppConfig, _args: argparse.Namespace) -> int:
    _, client, _, _ = _services(cfg)
    meta = client.fetch_market_metadata()
    cs = client.clock_sync()
    ob = client.fetch_order_book()
    fx, _bt = client.fetch_fx_mid()
    bid_d, ask_d = ob.depth_quote_within(cfg.liquidity.depth_band_bps)
    _print(
        {
            "symbol": meta.symbol,
            "status": meta.status,
            "tick_size": meta.tick_size,
            "step_size": meta.step_size,
            "min_qty": meta.min_qty,
            "max_qty": meta.max_qty,
            "market_max_qty": meta.market_max_qty,
            "min_notional": meta.min_notional,
            "max_notional": meta.max_notional,
            "weight_limit_1m": client.weight_limit_1m,
            "clock_offset_ms": cs.offset_ms,
            "clock_round_trip_ms": cs.round_trip_ms,
            "mid": ob.mid,
            "spread_bps": ob.spread_bps,
            f"depth_within_{cfg.liquidity.depth_band_bps:g}bps_quote": [bid_d, ask_d],
            "imbalance_top10": ob.imbalance(10),
            f"fx_{cfg.account.fx_symbol}": fx,
            "initial_capital_quote_at_live_fx": cfg.account.initial_capital / fx,
            "qty_step_value_quote": (meta.step_size or 0) * ob.mid,
        }
    )
    return 0


def _cmd_backfill(cfg: AppConfig, args: argparse.Namespace) -> int:
    _, _, _, history = _services(cfg)
    start = _date_ms(args.since)
    end = _date_ms(args.until) if args.until else None
    out = []
    for tf in _timeframes(cfg, args.timeframes):
        rep = history.backfill(tf, start, end, use_archive=not args.no_archive)
        out.append(
            {
                "timeframe": tf.value,
                "inserted": rep.candles_inserted,
                "received": rep.candles_received,
                "archive_files": rep.archive_files,
                "archive_missing": rep.archive_missing,
                "rest_ranges": rep.rest_ranges,
                "duplicates": rep.duplicates,
                "rejected_rows": rep.rejected_rows,
                "close_time_anomalies": rep.anomalies,
                "revisions": rep.revisions,
                "gaps_remaining": [g.as_dict() for g in rep.gaps_after],
            }
        )
    _print(out)
    return 0


def _cmd_backfill_flow(cfg: AppConfig, args: argparse.Namespace) -> int:
    from datetime import date, timedelta

    _, _, _, history = _services(cfg)
    d, end = date.fromisoformat(args.since), date.fromisoformat(args.until)
    results = {}
    while d <= end:
        results[d.isoformat()] = history.backfill_flow_archive(d)
        d += timedelta(days=1)
    _print(results)
    return 0


def _cmd_quality_report(cfg: AppConfig, args: argparse.Namespace) -> int:
    from cryptoquant.core.timeutils import utc_now_ms
    from cryptoquant.data.quality import assess

    factory, client, _, _ = _services(cfg)
    cs = client.clock_sync()
    with session_scope(factory) as s:
        rep = assess(
            s,
            cfg,
            utc_now_ms(),
            timeframes=tuple(_timeframes(cfg, args.timeframes)),
            clock_offset_ms=cs.offset_ms,
            clock_uncertainty_ms=cs.round_trip_ms // 2,
        )
    _print(rep.as_dict())
    return 0 if rep.ok else 2


def _cmd_verify_data(cfg: AppConfig, args: argparse.Namespace) -> int:
    from cryptoquant.core.timeutils import utc_now_ms
    from cryptoquant.data.verify import flow_vs_kline, realized_volatility
    from cryptoquant.db.repository import candle_bounds

    factory, _, _, history = _services(cfg)
    start = _date_ms(args.since)
    end = _date_ms(args.until) if args.until else utc_now_ms()
    tfs = sorted(cfg.market.timeframes, key=lambda t: t.ms)
    out: dict[str, Any] = {"coverage": {}, "confirmed_gaps": {}, "resample": [], "volatility": []}
    with session_scope(factory) as s:
        for tf in tfs:
            b = candle_bounds(s, cfg.market.symbol, tf)
            out["coverage"][tf.value] = (
                None if b is None else [ms_to_dt(b[0]).isoformat(), ms_to_dt(b[1]).isoformat()]
            )
            out["volatility"].append(realized_volatility(s, cfg.market.symbol, tf, start, end))
        out["flow_vs_kline"] = flow_vs_kline(s, cfg.market.symbol, start, end)
    for tf in tfs:
        out["confirmed_gaps"][tf.value] = [g.as_dict() for g in history.confirmed_gaps(tf)]
    for fine, coarse in itertools.pairwise(tfs):
        out["resample"].append(history.check_resample_consistency(fine, coarse, start, end))
    _print(out)
    return 0


def _cmd_collect(cfg: AppConfig, args: argparse.Namespace) -> int:
    import asyncio
    import signal

    from cryptoquant.data.collector import LiveCollector

    factory, client, _, history = _services(cfg)
    collector = LiveCollector(cfg, factory, client, history)

    async def main() -> Any:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, collector.stop)
        return await collector.run(args.duration_seconds)

    stats = asyncio.run(main())
    spreads = stats.spread_bps_samples
    _print(
        {
            "closed_candles": stats.closed_candles,
            "candles_inserted": stats.candles_inserted,
            "agg_trades": stats.agg_trades,
            "flow_bars_written": stats.flow_bars_written,
            "book_tickers": stats.book_tickers,
            "depth_updates": stats.depth_updates,
            "snapshots_stored": stats.snapshots_stored,
            "stream_connections": collector.stream.connections,
            "invalid_messages": collector.stream.invalid_messages,
            "reconnect_repairs": stats.reconnect_repairs,
            "spread_bps_max": max(spreads) if spreads else None,
            # Last verdict taken while streaming; after shutdown the book is stale by design.
            "last_running_heartbeat": collector.last_heartbeat,
        }
    )
    return 0


def _signal_inputs(cfg: AppConfig, args: argparse.Namespace) -> tuple[Any, int, int]:
    """Candle frames covering [since - warm-up, until] from the local database."""
    from cryptoquant.core.timeutils import utc_now_ms
    from cryptoquant.signals.pipeline import load_candle_frames, warmup_ms

    engine = create_db_engine(cfg.database.url, echo=cfg.database.echo)
    init_db(engine)
    factory = make_session_factory(engine)
    start = _date_ms(args.since)
    end = _date_ms(args.until) if args.until else utc_now_ms()
    with session_scope(factory) as s:
        candles = load_candle_frames(s, cfg.market.symbol, start - warmup_ms(cfg), end)
    return candles, start, end


def _cmd_signals(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Regime and signal counts (no returns) plus an explanation of the latest bar."""
    from cryptoquant.signals.pipeline import run_pipeline, summarize

    candles, start, _ = _signal_inputs(cfg, args)
    if any(df.empty for df in candles.values()):
        print("no candles stored for the requested range; run backfill first", file=sys.stderr)
        return 1
    run = run_pipeline(cfg, candles)
    out: dict[str, Any] = {"summary": summarize(run, start)}
    last = len(run.frame) - 1
    out["latest_bar"] = {
        "open_time": ms_to_dt(int(run.frame["open_time_ms"].iloc[last])).isoformat(),
        "regime": str(run.frame["regime"].iloc[last]),
        "strategies": {
            name: strat.explain(run.frame, run.signals[name], last)
            for name, strat in run.strategies.items()
        },
    }
    _print(out)
    return 0


def _cmd_lookahead_check(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Truncation test on real stored data; exit 2 if any output depends on the future."""
    import random

    from cryptoquant.signals.pipeline import DECISION_TF, run_pipeline, truncation_check

    candles, start, end = _signal_inputs(cfg, args)
    full = run_pipeline(cfg, candles)
    rng = random.Random(args.seed)
    span = (end - start) // DECISION_TF.ms
    cuts = sorted(
        start + rng.randrange(span) * DECISION_TF.ms + rng.choice([0, 1, 450_000])
        for _ in range(args.cuts)
    )
    results = truncation_check(cfg, candles, cuts, full=full)
    report = [
        {
            "cut": ms_to_dt(r.cut_ms).isoformat(),
            "rows_compared": r.rows_compared,
            "mismatched_columns": list(r.mismatched_columns),
        }
        for r in results
    ]
    ok = all(r.ok for r in results)
    _print({"ok": ok, "columns_checked": len(full.frame.columns), "cuts": report})
    return 0 if ok else 2


def _cmd_liquidity_check(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Watch the live book for a while, then run the gate for the given sizes."""
    import asyncio

    from cryptoquant.data.binance import PublicMarketDataClient
    from cryptoquant.db.repository import write_liquidity_check
    from cryptoquant.microstructure.live import BookSession

    client = PublicMarketDataClient(cfg)
    session = BookSession(cfg, client)

    async def main() -> list[Any]:
        task = asyncio.create_task(session.run())
        await asyncio.sleep(args.seconds)
        verdicts = [session.check(n) for n in args.notional]
        session.stop()
        await task
        return verdicts

    verdicts = asyncio.run(main())
    engine = create_db_engine(cfg.database.url, echo=cfg.database.echo)
    init_db(engine)
    with session_scope(make_session_factory(engine)) as s:
        for v in verdicts:
            write_liquidity_check(s, v, symbol=cfg.market.symbol, purpose="manual")
    _print([v.as_dict() for v in verdicts])
    return 0 if all(v.ok for v in verdicts) else 2


def _cmd_orderbook_validate(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Compare the live local book with freshly seeded books on real data."""
    import asyncio

    from cryptoquant.data.binance import PublicMarketDataClient
    from cryptoquant.microstructure.live import BookSession

    client = PublicMarketDataClient(cfg)
    session = BookSession(cfg, client)

    async def main() -> list[Any]:
        task = asyncio.create_task(session.run())
        results = []
        await asyncio.sleep(args.warmup)
        for _ in range(args.checks):
            res = await session.validate_once()
            results.append(res)
            await asyncio.sleep(args.interval)
        session.stop()
        await task
        return results

    results = asyncio.run(main())
    report = [
        None
        if r is None
        else {
            "at": ms_to_dt(r.at_ms).isoformat(),
            "update_id": r.update_id,
            "compared_levels": r.compared_levels,
            "mismatched_levels": r.mismatched_levels,
            "best_bid_equal": r.best_bid_equal,
            "best_ask_equal": r.best_ask_equal,
            "primary_coverage_bps": [round(x, 2) for x in r.primary_coverage_bps],
            "examples": r.examples,
        }
        for r in results
    ]
    ok = all(r is not None and r.ok for r in results)
    _print(
        {
            "ok": ok,
            "book_syncs": session.book.syncs,
            "gaps_detected": session.book.gaps_detected,
            "corruptions": session.book.corruptions_detected,
            "checks": report,
        }
    )
    return 0 if ok else 2


def _cmd_liquidity_report(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Rejection rates, reasons and examples from stored liquidity checks."""
    import statistics
    from collections import Counter

    from sqlalchemy import select

    from cryptoquant.db.models import LiquidityCheckRow, OrderBookSnapshotRow

    engine = create_db_engine(cfg.database.url, echo=cfg.database.echo)
    init_db(engine)
    start = _date_ms(args.since)
    out: dict[str, Any] = {"by_notional": {}, "examples_rejected": [], "snapshots": {}}
    with session_scope(make_session_factory(engine)) as s:
        rows = (
            s.execute(
                select(LiquidityCheckRow)
                .where(
                    LiquidityCheckRow.ts_ms >= start, LiquidityCheckRow.purpose.in_(args.purpose)
                )
                .order_by(LiquidityCheckRow.ts_ms)
            )
            .scalars()
            .all()
        )
        for n in sorted({r.quote_notional for r in rows}):
            sub = [r for r in rows if r.quote_notional == n]
            rej = [r for r in sub if not r.ok]
            costs = [r.round_trip_cost_bps for r in sub if r.round_trip_cost_bps is not None]
            out["by_notional"][f"{n:g}"] = {
                "checks": len(sub),
                "rejected": len(rej),
                "rejection_rate": round(len(rej) / len(sub), 4),
                "reasons": dict(Counter(x for r in rej for x in r.reasons).most_common()),
                "median_round_trip_cost_bps": statistics.median(costs) if costs else None,
                "max_round_trip_cost_bps": max(costs) if costs else None,
            }
        seen: set[tuple[str, ...]] = set()
        for r in rows:
            key = tuple(r.reasons)
            if r.ok or key in seen:
                continue
            seen.add(key)
            out["examples_rejected"].append(
                {
                    "at": ms_to_dt(r.ts_ms).isoformat(),
                    "quote_notional": r.quote_notional,
                    "reasons": r.reasons,
                    "spread_bps": r.spread_bps,
                    "checks": {
                        k: r.checks.get(k)
                        for k in (
                            "band_depth_quote",
                            "participation_of_band_depth",
                            "max_side_book_cost_bps",
                            "book_age_ms",
                            "stream_silence_ms",
                            "baseline_samples",
                            "mid_range_bps",
                            "coverage_bps",
                        )
                        if k in r.checks
                    },
                }
            )
        snaps = (
            s.execute(
                select(OrderBookSnapshotRow).where(
                    OrderBookSnapshotRow.local_ts_ms >= start,
                    OrderBookSnapshotRow.source.is_not(None),
                )
            )
            .scalars()
            .all()
        )
        v2 = [x for x in snaps if x.metrics and "depth_bands" in x.metrics]
        if v2:
            spreads = [x.spread_bps for x in v2]
            d10 = [min(x.bid_depth_quote or 0, x.ask_depth_quote or 0) for x in v2]
            out["snapshots"] = {
                "count": len(v2),
                "sources": dict(Counter(x.source for x in v2)),
                "spread_bps": {"median": statistics.median(spreads), "max": max(spreads)},
                f"min_side_depth_{cfg.liquidity.depth_band_bps:g}bps_quote": {
                    "median": statistics.median(d10),
                    "min": min(d10),
                },
                "min_coverage_bps": min(
                    min(x.bid_coverage_bps or 0, x.ask_coverage_bps or 0) for x in v2
                ),
            }
    _print(out)
    return 0


HOLDOUT_EXPERIMENT = "phase5_backtest"


def _report_path(cfg: AppConfig, scope: str) -> Any:
    return cfg.paths.data_dir / "reports" / f"phase5_{scope}.json"


def _cmd_backtest(cfg: AppConfig, args: argparse.Namespace) -> int:
    """Run the pre-registered Phase 5 study (docs/BACKTEST_PROTOCOL.md)."""
    import hashlib
    from pathlib import Path

    from cryptoquant.backtest.study import run_study
    from cryptoquant.core.timeutils import utc_now_ms
    from cryptoquant.db.models import HoldoutAccessRow
    from cryptoquant.signals.pipeline import load_candle_frames

    engine = create_db_engine(cfg.database.url, echo=cfg.database.echo)
    init_db(engine)
    factory = make_session_factory(engine)
    sealed = cfg.backtest.period(cfg.backtest.sealed_period)
    trials = None
    if args.scope == "test":
        if not args.unseal_test:
            print(
                "the test scope is the single final evaluation: pass --unseal-test", file=sys.stderr
            )
            return 2
        dev_path = _report_path(cfg, "dev")
        if not dev_path.exists():
            print(f"run the dev scope first ({dev_path} missing)", file=sys.stderr)
            return 2
        dev = json.loads(dev_path.read_text())
        trials = {
            name: tuple(block["grid"]["trial_moments"][cfg.backtest.periods[0].name])
            for name, block in dev["strategies"].items()
        }
        with session_scope(factory) as s:
            previous = s.query(HoldoutAccessRow).filter_by(experiment=HOLDOUT_EXPERIMENT).count()
            if previous and not args.allow_repeat_access:
                print(
                    f"the test set was already evaluated {previous} time(s); "
                    "repeat access is refused (see holdout_access)",
                    file=sys.stderr,
                )
                return 2
            blob = json.dumps(cfg.model_dump(mode="json", exclude={"env"}), sort_keys=True)
            # The access is recorded before the run, so a crash still counts as a look.
            s.add(
                HoldoutAccessRow(
                    ts_ms=utc_now_ms(),
                    experiment=HOLDOUT_EXPERIMENT,
                    test_start_ms=sealed.start_ms,
                    test_end_ms=sealed.end_ms,
                    note=json.dumps(
                        {
                            "config_sha256": hashlib.sha256(blob.encode()).hexdigest()[:16],
                            "previous_accesses": previous,
                            "reason": args.reason,
                        }
                    ),
                )
            )
    end = sealed.start_ms if args.scope == "dev" else sealed.end_ms
    with session_scope(factory) as s:
        candles = load_candle_frames(s, cfg.market.symbol, 0, end)
    result = run_study(
        cfg,
        candles,
        args.scope,
        unsealed=args.scope == "test",
        progress=lambda m: print(m, file=sys.stderr, flush=True),
        trials=trials,
    )
    with session_scope(factory) as s:
        result["holdout_access"] = [
            {"at": ms_to_dt(r.ts_ms).isoformat(), "note": r.note}
            for r in s.query(HoldoutAccessRow).filter_by(experiment=HOLDOUT_EXPERIMENT)
        ]
    out = Path(args.out) if args.out else _report_path(cfg, args.scope)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1, default=float))
    print(f"wrote {out}", file=sys.stderr)
    return 0


def _cmd_backtest_report(cfg: AppConfig, args: argparse.Namespace) -> int:
    from pathlib import Path

    from cryptoquant.backtest.report import render

    dev = json.loads(_report_path(cfg, "dev").read_text())
    test_path = _report_path(cfg, "test")
    test = json.loads(test_path.read_text()) if test_path.exists() else None
    Path(args.out).write_text(render(dev, test))
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


def _forward_ledger(cfg: AppConfig) -> Any:
    from pathlib import Path

    from cryptoquant.forward.ledger import Ledger

    return Ledger(Path(cfg.forward.ledger_dir))


def _cmd_forward_freeze(cfg: AppConfig, _args: argparse.Namespace) -> int:
    """Freeze the strategy: record commit, fingerprint and the forward start (once)."""
    from pathlib import Path

    from cryptoquant.forward.live import freeze

    rec = freeze(cfg, _forward_ledger(cfg), Path.cwd())
    _print({k: v for k, v in rec.items() if k != "experiment_config"})
    return 0


def _cmd_forward_step(cfg: AppConfig, args: argparse.Namespace) -> int:
    """One forward-validation run: candles, decisions, paper execution (no real orders)."""
    from cryptoquant.core.timeutils import utc_now_ms
    from cryptoquant.data.binance import PublicMarketDataClient
    from cryptoquant.forward.live import LiveBookObserver, RestSource
    from cryptoquant.forward.step import ForwardStep

    client = PublicMarketDataClient(cfg)
    seconds = args.seconds if args.seconds is not None else cfg.forward.observe_seconds
    step = ForwardStep(
        cfg, _forward_ledger(cfg), RestSource(client), LiveBookObserver(cfg, client, seconds)
    )
    res = step.process(utc_now_ms())
    _print(res.run)
    return res.exit_code


def _cmd_forward_report(cfg: AppConfig, args: argparse.Namespace) -> int:
    from pathlib import Path

    from cryptoquant.core.timeutils import utc_now_ms
    from cryptoquant.forward.report import build, render

    rep = build(cfg, _forward_ledger(cfg), utc_now_ms())
    Path(args.out).write_text(render(rep))
    Path(args.json).write_text(json.dumps(rep, indent=2, default=str) + "\n")
    print(f"wrote {args.out} and {args.json}", file=sys.stderr)
    return 0


def _add_backtest_parsers(sub: Any) -> None:
    bt = sub.add_parser("backtest", help="Phase 5 study (dev: train+validation; test: sealed)")
    bt.add_argument("--scope", choices=["dev", "test"], required=True)
    bt.add_argument(
        "--unseal-test",
        action="store_true",
        help="evaluate the sealed test period (recorded in holdout_access)",
    )
    bt.add_argument(
        "--allow-repeat-access",
        action="store_true",
        help="evaluate the test set again; the repeat is recorded and reported",
    )
    bt.add_argument("--reason", default="pre-registered final evaluation")
    bt.add_argument("--out", help="JSON output path")
    br = sub.add_parser("backtest-report", help="Markdown report from the study JSON files")
    br.add_argument("--out", default="docs/BACKTEST_RESULTS.md")
    sub.add_parser("forward-freeze", help="Phase 6: freeze the strategy (once)")
    fs = sub.add_parser("forward-step", help="Phase 6: one forward run (paper only)")
    fs.add_argument("--seconds", type=float, help="order-book observation seconds")
    fr = sub.add_parser("forward-report", help="Phase 6: forward-validation report")
    fr.add_argument("--out", default="docs/FORWARD_REPORT.md")
    fr.add_argument("--json", default="forward_ledger/report.json")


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

    sub.add_parser("market-info", help="live symbol filters, clock offset, book, FX")
    bf = sub.add_parser("backfill", help="download history (archives + REST), repair gaps")
    bf.add_argument("--since", required=True, help="UTC date, e.g. 2020-01-01")
    bf.add_argument("--until", help="UTC date (default: latest closed candle)")
    bf.add_argument("--timeframes", nargs="+", choices=[t.value for t in Timeframe])
    bf.add_argument("--no-archive", action="store_true", help="REST only")
    bff = sub.add_parser("backfill-flow", help="taker-flow bars from aggTrades archives")
    bff.add_argument("--since", required=True)
    bff.add_argument("--until", required=True)
    qr = sub.add_parser("quality-report", help="freshness/completeness gate; exit 2 if not ok")
    qr.add_argument("--timeframes", nargs="+", choices=[t.value for t in Timeframe])
    vd = sub.add_parser("verify-data", help="cross-timeframe and flow-vs-kline checks, stats")
    vd.add_argument("--since", required=True)
    vd.add_argument("--until")
    co = sub.add_parser("collect", help="run the live collector")
    co.add_argument("--duration-seconds", type=float, default=None)
    sg = sub.add_parser("signals", help="regimes and strategy signals on stored candles")
    sg.add_argument("--since", required=True)
    sg.add_argument("--until")
    la = sub.add_parser("lookahead-check", help="truncation test on stored candles; exit 2 on leak")
    la.add_argument("--since", required=True)
    la.add_argument("--until")
    la.add_argument("--cuts", type=int, default=10)
    la.add_argument("--seed", type=int, default=0)
    lq = sub.add_parser("liquidity-check", help="live liquidity gate verdicts; exit 2 on veto")
    lq.add_argument("--seconds", type=float, default=60.0, help="observe before judging")
    lq.add_argument("--notional", type=float, nargs="+", default=[25.0], help="quote sizes")
    ov = sub.add_parser("orderbook-validate", help="local book vs fresh snapshots (real data)")
    ov.add_argument("--checks", type=int, default=5)
    ov.add_argument("--interval", type=float, default=10.0)
    ov.add_argument("--warmup", type=float, default=5.0)
    lr = sub.add_parser("liquidity-report", help="rejection rates and examples from stored checks")
    lr.add_argument("--since", required=True)
    lr.add_argument("--purpose", nargs="+", default=["probe", "event", "decision", "manual"])
    _add_backtest_parsers(sub)
    return parser


_COMMANDS = {
    "show-config": _cmd_show_config,
    "safety-status": _cmd_safety_status,
    "init-db": _cmd_init_db,
    "kill": _cmd_kill,
    "release-kill": _cmd_release_kill,
    "market-info": _cmd_market_info,
    "backfill": _cmd_backfill,
    "backfill-flow": _cmd_backfill_flow,
    "quality-report": _cmd_quality_report,
    "verify-data": _cmd_verify_data,
    "collect": _cmd_collect,
    "signals": _cmd_signals,
    "lookahead-check": _cmd_lookahead_check,
    "liquidity-check": _cmd_liquidity_check,
    "orderbook-validate": _cmd_orderbook_validate,
    "liquidity-report": _cmd_liquidity_report,
    "backtest": _cmd_backtest,
    "backtest-report": _cmd_backtest_report,
    "forward-freeze": _cmd_forward_freeze,
    "forward-step": _cmd_forward_step,
    "forward-report": _cmd_forward_report,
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
