"""Подключение к DuckDB и служебные операции OLAP-хранилища."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Iterable, Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from types import TracebackType
from typing import Any

import duckdb
import pandas as pd

from src.config import OLAP_DB_PATH

LOGGER = logging.getLogger(__name__)

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def load_schema_sql(path: Path = SCHEMA_PATH) -> str:
    """Читает DDL-скрипт схемы «Звезда»."""
    return path.read_text(encoding="utf-8")


def split_statements(sql: str) -> list[str]:
    """Делит скрипт на отдельные операторы, отбрасывая комментарии."""
    without_comments: list[str] = []
    for line in sql.splitlines():
        stripped = line.split("--", 1)[0]
        without_comments.append(stripped)
    return [
        statement.strip()
        for statement in "\n".join(without_comments).split(";")
        if statement.strip()
    ]


class OlapDatabase(AbstractContextManager["OlapDatabase"]):
    """Тонкая обёртка над DuckDB с идемпотентной инициализацией схемы."""

    def __init__(
        self,
        path: str | Path = OLAP_DB_PATH,
        read_only: bool = False,
    ) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self._connection: duckdb.DuckDBPyConnection | None = None

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        if self._connection is None:
            if str(self.path) != ":memory:":
                self.path.parent.mkdir(parents=True, exist_ok=True)
            self._connection = duckdb.connect(str(self.path), read_only=self.read_only)
        return self._connection

    def close(self) -> None:
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def __enter__(self) -> OlapDatabase:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def initialize(self, schema_sql: str | None = None) -> None:
        """Создаёт измерения, факты и служебные таблицы, если их ещё нет."""
        script = schema_sql if schema_sql is not None else load_schema_sql()
        for statement in split_statements(script):
            self.connection.execute(statement)
        self._apply_migrations()
        LOGGER.debug("Схема OLAP инициализирована: %s", self.path)

    def _apply_migrations(self) -> None:
        """Дополняет старые снимки колонками, появившимися в новых версиях."""
        migrations: tuple[tuple[str, str, str], ...] = (
            ("dim_book", "quality_status", "VARCHAR DEFAULT 'ok'"),
            ("dim_book", "quality_reason", "VARCHAR"),
        )
        for table, column, definition in migrations:
            exists = self.scalar(
                """
                SELECT COUNT(*) FROM information_schema.columns
                WHERE table_schema = 'main' AND table_name = ? AND column_name = ?
                """,
                [table, column],
            )
            if not exists:
                self.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
                LOGGER.info("Миграция схемы: %s.%s добавлена", table, column)

    def execute(
        self, sql: str, params: Sequence[Any] | dict[str, Any] | None = None
    ) -> duckdb.DuckDBPyConnection:
        return (
            self.connection.execute(sql, params)
            if params is not None
            else self.connection.execute(sql)
        )

    def query(
        self, sql: str, params: Sequence[Any] | dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Возвращает строки как словари."""
        cursor = self.execute(sql, params)
        columns = [description[0] for description in cursor.description or []]
        return [dict(zip(columns, row, strict=True)) for row in cursor.fetchall()]

    def query_df(
        self, sql: str, params: Sequence[Any] | dict[str, Any] | None = None
    ) -> pd.DataFrame:
        return self.execute(sql, params).df()

    def scalar(self, sql: str, params: Sequence[Any] | dict[str, Any] | None = None) -> Any:
        rows = self.execute(sql, params).fetchall()
        return rows[0][0] if rows else None

    def upsert_dataframe(
        self,
        table: str,
        frame: pd.DataFrame,
        key_columns: Sequence[str],
        batch_size: int = 5000,
    ) -> int:
        """Вставляет DataFrame с обновлением существующих ключей."""
        if frame.empty:
            return 0
        columns = list(frame.columns)
        update_columns = [column for column in columns if column not in key_columns]
        column_list = ", ".join(columns)
        if update_columns:
            conflict_action = "DO UPDATE SET " + ", ".join(
                f"{column} = excluded.{column}" for column in update_columns
            )
        else:
            conflict_action = "DO NOTHING"
        sql = (
            f"INSERT INTO {table} ({column_list}) "
            f"SELECT {column_list} FROM staging_frame "
            f"ON CONFLICT ({', '.join(key_columns)}) {conflict_action}"
        )

        total = 0
        for start in range(0, len(frame), batch_size):
            batch = frame.iloc[start : start + batch_size]
            self.connection.register("staging_frame", batch)
            try:
                self.connection.execute(sql)
            finally:
                self.connection.unregister("staging_frame")
            total += len(batch)
        return total

    def insert_rows(
        self,
        table: str,
        rows: Iterable[dict[str, Any]],
        key_columns: Sequence[str],
    ) -> int:
        """Вставляет список словарей через DataFrame и upsert."""
        materialized = list(rows)
        if not materialized:
            return 0
        return self.upsert_dataframe(table, pd.DataFrame(materialized), key_columns)

    def table_counts(self) -> dict[str, int]:
        """Возвращает число строк в основных таблицах для контроля снимка."""
        tables = (
            "dim_date",
            "dim_author",
            "dim_book",
            "dim_direction",
            "dim_source",
            "bridge_book_direction",
            "fact_interest_daily",
            "stg_candidate",
        )
        return {table: int(self.scalar(f"SELECT COUNT(*) FROM {table}") or 0) for table in tables}

    def checkpoint(self) -> None:
        self.connection.execute("CHECKPOINT")

    def export_snapshot(self, target: str | Path) -> Path:
        """Создаёт копию базы для офлайн-демонстрации."""
        destination = Path(target)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.checkpoint()
        self.close()
        shutil.copy2(self.path, destination)
        LOGGER.info("Демо-снимок сохранён: %s", destination)
        return destination
