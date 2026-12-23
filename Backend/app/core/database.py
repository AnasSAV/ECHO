"""
The SQLite database: everything that should outlive a restart but isn't a file.

It holds the results of the models, the custom datasets and the unfinished jobs. Redis keeps
what may be lost at any time: which sessions are alive, and what they uploaded.
"""
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from .settings import settings

# One entry per version of the schema. Never change an entry that was released; add another.
MIGRATIONS = [
    [
        """CREATE TABLE results (
            namespace TEXT NOT NULL,
            key TEXT NOT NULL,
            payload BLOB NOT NULL,
            keep INTEGER NOT NULL,
            used_at REAL NOT NULL,
            PRIMARY KEY (namespace, key)
        )""",
        "CREATE INDEX results_by_use ON results (used_at)",
        """CREATE TABLE datasets (
            id INTEGER PRIMARY KEY,
            sid TEXT NOT NULL,
            name TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (sid, name)
        )""",
        """CREATE TABLE dataset_files (
            id INTEGER PRIMARY KEY,
            dataset_id INTEGER NOT NULL REFERENCES datasets (id) ON DELETE CASCADE,
            filename TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            duration REAL NOT NULL,
            sample_rate INTEGER NOT NULL,
            size INTEGER NOT NULL,
            uploaded_at TEXT NOT NULL,
            labels TEXT NOT NULL DEFAULT '{}',
            UNIQUE (dataset_id, filename)
        )""",
        """CREATE TABLE jobs (
            id TEXT PRIMARY KEY,
            sid TEXT NOT NULL,
            kind TEXT NOT NULL,
            model TEXT NOT NULL,
            dataset TEXT NOT NULL,
            files TEXT NOT NULL,
            paused INTEGER NOT NULL,
            created_at REAL NOT NULL
        )""",
    ],
]


class Database:
    """One connection, used by one thread at a time. Statements here take well under a millisecond."""

    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(path, timeout=10, check_same_thread=False, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode = WAL")
        self._connection.execute("PRAGMA synchronous = NORMAL")
        self._connection.execute("PRAGMA foreign_keys = ON")
        self._migrate()

    def _migrate(self) -> None:
        with self.transaction() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > len(MIGRATIONS):
                raise RuntimeError("The database was written by a newer version of ECHO")
            for statements in MIGRATIONS[version:]:
                for statement in statements:
                    db.execute(statement)
            db.execute(f"PRAGMA user_version = {len(MIGRATIONS)}")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """All of the block's changes or none, with no other writer in between."""
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
            self._connection.execute("COMMIT")

    def query(self, sql: str, parameters=()) -> list[sqlite3.Row]:
        with self._lock:
            return self._connection.execute(sql, parameters).fetchall()

    def execute(self, sql: str, parameters=()) -> int:
        """Runs one statement and returns how many rows it changed."""
        with self._lock:
            return self._connection.execute(sql, parameters).rowcount

    def close(self) -> None:
        with self._lock:
            self._connection.close()


_database: Optional[Database] = None
_opening = threading.Lock()


def database() -> Database:
    """The application's database, opened on first use."""
    global _database
    if _database is None:
        with _opening:
            if _database is None:
                _database = Database(settings.DATABASE_PATH)
    return _database
