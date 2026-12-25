"""Engine and session helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event, inspect
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from ..config import get_settings
from .models import Base

_engines: dict[str, Engine] = {}


class DatabaseNotReadyError(RuntimeError):
    """Raised when the database has not been initialized."""


def _enable_foreign_keys(dbapi_connection, _record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def get_engine(url: str | None = None) -> Engine:
    """Return a cached engine. SQLite connections enforce foreign keys."""
    url = url or get_settings().database_url
    if url not in _engines:
        options: dict[str, object] = {}
        if url.startswith("sqlite"):
            options["connect_args"] = {"check_same_thread": False}
            if url in ("sqlite://", "sqlite:///:memory:"):
                options["poolclass"] = StaticPool
            else:
                Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(url, **options)
        if url.startswith("sqlite"):
            event.listen(engine, "connect", _enable_foreign_keys)
        _engines[url] = engine
    return _engines[url]


def dispose_engine(url: str | None = None) -> None:
    """Close and forget a cached engine."""
    engine = _engines.pop(url or get_settings().database_url, None)
    if engine is not None:
        engine.dispose()


def create_schema(engine: Engine, *, reset: bool = False) -> None:
    """Create all tables, optionally dropping existing ones first."""
    if reset:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def is_ready(engine: Engine | None = None) -> bool:
    """Return True if the schema exists and contains readings."""
    engine = engine or get_engine()
    if not inspect(engine).has_table("dataset_info"):
        return False
    with engine.connect() as connection:
        row = connection.exec_driver_sql("SELECT 1 FROM water_readings LIMIT 1").first()
        done = connection.exec_driver_sql("SELECT value FROM dataset_info WHERE key='status'").first()
    return row is not None and done is not None and done[0] == "ready"


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    """Provide a transactional session that commits on success and rolls back on error."""
    factory = sessionmaker(bind=engine or get_engine(), expire_on_commit=False)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
