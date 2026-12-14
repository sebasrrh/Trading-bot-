"""Engine and session management."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine, event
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


def init_db(engine: Engine) -> None:
    """Create missing tables and record the schema version. Idempotent.

    Schema migrations (Alembic) will be introduced with the PostgreSQL upgrade; until
    then a version mismatch is reported rather than silently ignored.
    """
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
