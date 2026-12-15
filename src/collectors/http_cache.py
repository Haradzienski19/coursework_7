"""SQLite-кэш ответов источников с TTL."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from src.config import CACHE_DB_PATH, CACHE_TTL_HOURS

SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_cache (
    url TEXT PRIMARY KEY,
    fetched_at REAL NOT NULL,
    status INTEGER NOT NULL,
    body TEXT NOT NULL
);
"""


@dataclass(frozen=True, slots=True)
class CacheEntry:
    url: str
    fetched_at: float
    status: int
    body: str

    def is_expired(self, ttl_hours: int) -> bool:
        return (time.time() - self.fetched_at) > ttl_hours * 3600


class HttpCache:
    """Хранит тела ответов, чтобы демонстрация работала офлайн."""

    def __init__(self, path: str | Path = CACHE_DB_PATH, ttl_hours: int = CACHE_TTL_HOURS):
        self.path = Path(path)
        self.ttl_hours = ttl_hours
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def get(self, url: str, ttl_hours: int | None = None) -> CacheEntry | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT url, fetched_at, status, body FROM raw_cache WHERE url = ?",
                (url,),
            ).fetchone()
        if row is None:
            return None
        entry = CacheEntry(
            url=row["url"],
            fetched_at=row["fetched_at"],
            status=row["status"],
            body=row["body"],
        )
        if entry.is_expired(self.ttl_hours if ttl_hours is None else ttl_hours):
            return None
        return entry

    def put(self, url: str, status: int, body: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO raw_cache (url, fetched_at, status, body)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(url) DO UPDATE SET
                    fetched_at = excluded.fetched_at,
                    status = excluded.status,
                    body = excluded.body
                """,
                (url, time.time(), status, body),
            )

    def clear_expired(self, ttl_hours: int | None = None) -> int:
        threshold = time.time() - (self.ttl_hours if ttl_hours is None else ttl_hours) * 3600
        with self._connect() as connection:
            cursor = connection.execute("DELETE FROM raw_cache WHERE fetched_at < ?", (threshold,))
        return cursor.rowcount
