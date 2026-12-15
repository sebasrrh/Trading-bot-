"""Engine and session management."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Connection, Engine, create_engine, event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from cryptoquant.core.timeutils import utc_now_ms
from cryptoquant.db.models import SCHEMA_VERSION, Base, SystemStateRow


def create_db_engine(url: str, *, echo: bool = False) -> Engine:
    parsed = make_url(url)
    is_sqlite = parsed.get_backend_name() == "sqlite"
    in_memory = is_sqlite and parsed.database in (None, "", ":memory:")
    if is_sqlite and not in_memory and parsed.database:
        Path(parsed.database).parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(url, echo=echo)

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=5000")
            if not in_memory:
                # WAL: readers (dashboard) never block the writer (trading loop).
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
            cur.close()

    return engine


def _migrate_1_to_2(conn: Connection) -> None:
    """Add order-book provenance columns. v1 snapshots came from the 20-level partial
    stream, so their 10 bps band depth is a lower bound: say so in the row."""
    for col, typ in (
        ("source", "VARCHAR(32)"),
        ("bid_coverage_bps", "FLOAT"),
        ("ask_coverage_bps", "FLOAT"),
        ("metrics", "JSON"),
    ):
        conn.execute(text(f"ALTER TABLE orderbook_snapshots ADD COLUMN {col} {typ}"))
    conn.execute(
        text(
            "UPDATE orderbook_snapshots SET source = 'partial_stream', metrics = :m "
            "WHERE source IS NULL"
        ),
        {
            "m": json.dumps(
                {
                    "note": "schema v1 row from the top-20 partial stream; band depth "
                    "fields are lower bounds (coverage under 1 bps)"
                }
            )
        },
    )


# version -> step that upgrades it to version + 1 (tables new in a version are created
# by create_all; steps only alter existing tables).
_MIGRATIONS = {1: _migrate_1_to_2}


def _current_version(engine: Engine) -> int | None:
    if not inspect(engine).has_table("system_state"):
        return None
    with Session(engine) as session:
        row = session.get(SystemStateRow, "schema_version")
        return None if row is None else int(row.value["version"])


def init_db(engine: Engine) -> None:
    """Create missing tables, apply known migrations, record the schema version.

    Idempotent. An unknown (newer or unmigratable) version is an error, never ignored.
    """
    version = _current_version(engine)
    if version is not None and version < SCHEMA_VERSION:
        with engine.begin() as conn:
            while version < SCHEMA_VERSION:
                step = _MIGRATIONS.get(version)
                if step is None:
                    raise RuntimeError(f"no migration from schema version {version}")
                step(conn)
                version += 1
            conn.execute(
                text(
                    "UPDATE system_state SET value = :v, updated_at_ms = :t "
                    "WHERE key = 'schema_version'"
                ),
                {"v": json.dumps({"version": version}), "t": utc_now_ms()},
            )
    Base.metadata.create_all(engine)
    with Session(engine) as session, session.begin():
        row = session.get(SystemStateRow, "schema_version")
        if row is None:
            session.add(
                SystemStateRow(
                    key="schema_version",
                    value={"version": SCHEMA_VERSION},
                    updated_at_ms=utc_now_ms(),
                )
            )
        elif row.value.get("version") != SCHEMA_VERSION:
            raise RuntimeError(
                f"database schema version {row.value.get('version')} != code {SCHEMA_VERSION}; "
                "migrate before running"
            )


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on any exception."""
    session = factory()
    try:
        yield session
        session.commit()
    except BaseException:
        session.rollback()
        raise
    finally:
        session.close()
