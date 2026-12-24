"""Optional private SQLite backing for one worker's cumulative key usage.

Only aggregates go to disk. Active tasks, their reservations and the rolling
rate window belong to the running process. The ledger serializes all access.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


class UsageStore:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.touch(mode=0o600)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=0.05)
        self._pending: list[tuple[str, str, str, str, float, str | None, float | None]] = []
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.executescript("""
            CREATE TABLE IF NOT EXISTS requests (
                key_id TEXT PRIMARY KEY, used INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS spend (
                key_id TEXT, day TEXT, model TEXT, modality TEXT, amount REAL, tasks INTEGER,
                PRIMARY KEY (key_id, day, model, modality)
            );
            CREATE TABLE IF NOT EXISTS scopes (
                key_id TEXT, scope TEXT, amount REAL, tasks INTEGER, scope_limit REAL,
                PRIMARY KEY (key_id, scope)
            );
        """)

    def requests(self) -> sqlite3.Cursor:
        return self._db.execute("SELECT key_id, used FROM requests")

    def spend(self) -> sqlite3.Cursor:
        return self._db.execute("SELECT key_id, day, model, modality, amount, tasks FROM spend")

    def scopes(self) -> sqlite3.Cursor:
        return self._db.execute("SELECT key_id, scope, amount, tasks, scope_limit FROM scopes")

    def admit(self, key_id: str) -> None:
        # No further admissions while a previous charge cannot be saved.
        self._flush()
        with self._db:
            self._db.execute("""
                INSERT INTO requests VALUES (?, 1)
                ON CONFLICT(key_id) DO UPDATE SET used = used + 1
            """, (key_id,))

    def settle(self, key_id: str, day: str, model: str, modality: str, amount: float,
               scope: str | None, scope_limit: float | None) -> None:
        self._pending.append((key_id, day, model, modality, amount, scope, scope_limit))
        self._flush()

    def _flush(self) -> None:
        # A busy database rolls the whole transaction back. Keep those charges
        # for the next write or graceful shutdown and clear only after commit.
        if not self._pending:
            return
        with self._db:
            for key_id, day, model, modality, amount, scope, scope_limit in self._pending:
                self._db.execute("""
                    INSERT INTO spend VALUES (?, ?, ?, ?, ?, 1)
                    ON CONFLICT(key_id, day, model, modality)
                    DO UPDATE SET amount = amount + excluded.amount, tasks = tasks + 1
                """, (key_id, day, model, modality, amount))
                if scope is not None:
                    self._db.execute("""
                        INSERT INTO scopes VALUES (?, ?, ?, 1, ?)
                        ON CONFLICT(key_id, scope) DO UPDATE SET
                            amount = amount + excluded.amount, tasks = tasks + 1,
                            scope_limit = excluded.scope_limit
                    """, (key_id, scope, amount, scope_limit))
        self._pending.clear()

    def clear(self) -> None:
        with self._db:
            self._db.execute("DELETE FROM requests")
            self._db.execute("DELETE FROM spend")
            self._db.execute("DELETE FROM scopes")
        self._pending.clear()

    def close(self) -> None:
        try:
            self._flush()
        finally:
            self._db.close()
