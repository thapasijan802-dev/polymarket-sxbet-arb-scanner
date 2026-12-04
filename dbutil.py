"""SQLite hygiene: WAL + NORMAL sync + busy timeout, and ONE in-process writer lock for all sync writers."""

from __future__ import annotations

from contextlib import closing, contextmanager
import logging
import sqlite3
import threading
import time
from typing import Any, Iterator

logger = logging.getLogger(__name__)

# Serializes every synchronous sqlite3 writer in this process (engine, metrics, balances, alias cache) so they
# never contend with each other for the WAL write lock; aiosqlite/matcher writers are covered by busy_timeout.
DB_WRITE_LOCK = threading.RLock()


def configure_sqlite(db_path: Any) -> dict[str, Any]:
    """Persistently enable WAL and return the effective pragmas (idempotent, safe at every startup)."""
    with closing(sqlite3.connect(str(db_path), timeout=10.0)) as c:
        mode = c.execute("PRAGMA journal_mode=WAL").fetchone()[0]
        c.execute("PRAGMA synchronous=NORMAL")
        c.execute("PRAGMA busy_timeout=5000")
        c.execute("PRAGMA wal_autocheckpoint=1000")
        return {"journal_mode": mode, "synchronous": c.execute("PRAGMA synchronous").fetchone()[0]}


@contextmanager
def write_conn(db_path: Any, *, timeout: float = 5.0) -> Iterator[sqlite3.Connection]:
    """Serialized, explicitly closed write connection with busy_timeout; commits on success."""
    with DB_WRITE_LOCK:
        with closing(sqlite3.connect(str(db_path), timeout=timeout)) as c:
            c.execute("PRAGMA busy_timeout=5000")
            c.execute("PRAGMA synchronous=NORMAL")
            with c:
                yield c


def write_many(db_path: Any, sql: str, rows: list[tuple[Any, ...]], *, retries: int = 2) -> bool:
    """Batched write with a short retry on 'database is locked' (never raises)."""
    if not rows:
        return True
    for attempt in range(retries + 1):
        try:
            with write_conn(db_path) as c:
                c.executemany(sql, rows)
            return True
        except sqlite3.OperationalError as exc:
            if "locked" in str(exc) and attempt < retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            logger.warning("sqlite batch write failed (%d rows): %s", len(rows), exc)
            return False
        except sqlite3.Error as exc:
            logger.warning("sqlite batch write failed (%d rows): %s", len(rows), exc)
            return False
    return False
