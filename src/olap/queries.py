"""OLAP-запросы: Slice, Dice, Roll-up, Drill-down и витринные выборки."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

from src.olap.db import OlapDatabase

DateLike = int | date | datetime | str | None


def to_date_id(value: DateLike) -> int | None:
    """Приводит дату к ключу ``YYYYMMDD``."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError("Дата не может быть логическим значением")
    if isinstance(value, int):
        return value
    if isinstance(value, datetime):
        return value.year * 10000 + value.month * 100 + value.day
    if isinstance(value, date):
        return value.year * 10000 + value.month * 100 + value.day
    if isinstance(value, str):
        parsed = datetime.strptime(value, "%Y-%m-%d")
        return parsed.year * 10000 + parsed.month * 100 + parsed.day
    raise TypeError(f"Неподдерживаемый тип даты: {type(value)!r}")


def _date_filter(
    alias: str,
    date_from: DateLike,
    date_to: DateLike,
) -> tuple[list[str], list[Any]]:
    conditions: list[str] = []
    params: list[Any] = []
    start = to_date_id(date_from)
    end = to_date_id(date_to)
    if start is not None:
        conditions.append(f"{alias}.date_id >= ?")
        params.append(start)
    if end is not None:
        conditions.append(f"{alias}.date_id <= ?")
        params.append(end)
    return conditions, params


def _in_clause(column: str, values: Sequence[str]) -> tuple[str, list[Any]]:
    placeholders = ", ".join("?" for _ in values)
    return f"{column} IN ({placeholders})", list(values)


def slice_contour(
    db: OlapDatabase,
    contour: str,
    date_from: DateLike = None,
    date_to: DateLike = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Slice: один срез по контуру источников (RU или World)."""
    conditions, params = _date_filter("f", date_from, date_to)
    conditions.insert(0, "s.contour = ?")
    params.insert(0, contour)
    where = " AND ".join(conditions)
    sql = f"""
        SELECT
            b.book_id,
            b.title,
            b.age_category,
            SUM(f.views_count) AS views_count,
            SUM(f.mentions_count) AS mentions_count,
            MAX(f.z_score_30) AS z_score_30,
            MAX(f.accel_7_30) AS accel_7_30,
            COUNT(*) AS points
        FROM fact_interest_daily AS f
        JOIN dim_book AS b ON b.book_id = f.book_id
        JOIN dim_source AS s ON s.source_id = f.source_id
        WHERE {where}
        GROUP BY b.book_id, b.title, b.age_category
        ORDER BY views_count DESC, b.title
    """
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return db.query(sql, params)


def dice_directions(
    db: OlapDatabase,
    macro_regions: Sequence[str] | None = None,
    genres: Sequence[str] | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
    date_from: DateLike = None,
    date_to: DateLike = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Dice: подкуб по регионам, жанрам, годам публикации и периоду."""
    conditions, params = _date_filter("f", date_from, date_to)
    if macro_regions:
        clause, clause_params = _in_clause("d.macro_region", macro_regions)
        conditions.append(clause)
        params.extend(clause_params)
    if genres:
        clause, clause_params = _in_clause("d.genre", genres)
        conditions.append(clause)
        params.extend(clause_params)
    if year_from is not None:
        conditions.append("b.first_published_year >= ?")
        params.append(year_from)
    if year_to is not None:
        conditions.append("b.first_published_year <= ?")
        params.append(year_to)

    where = " AND ".join(conditions) if conditions else "TRUE"
    sql = f"""
        SELECT
            b.book_id,
            b.title,
            b.first_published_year,
            d.macro_region,
            d.genre,
            d.form,
            SUM(f.views_count * bd.weight) AS views_count,
            SUM(f.mentions_count * bd.weight) AS mentions_count,
            MAX(f.z_score_30) AS z_score_30,
            MAX(f.accel_7_30) AS accel_7_30
        FROM fact_interest_daily AS f
        JOIN dim_book AS b ON b.book_id = f.book_id
        JOIN bridge_book_direction AS bd ON bd.book_id = b.book_id
        JOIN dim_direction AS d ON d.direction_id = bd.direction_id
        WHERE {where}
        GROUP BY b.book_id, b.title, b.first_published_year, d.macro_region, d.genre, d.form
        ORDER BY views_count DESC, b.title
    """
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return db.query(sql, params)


def rollup_directions(
    db: OlapDatabase,
    date_from: DateLike = None,
    date_to: DateLike = None,
) -> list[dict[str, Any]]:
    """Roll-up: книга -> жанр -> макрорегион -> итог."""
    conditions, params = _date_filter("f", date_from, date_to)
    where = " AND ".join(conditions) if conditions else "TRUE"
    sql = f"""
        WITH aggregated AS (
            SELECT
                b.book_id,
                b.title,
                COALESCE(d.macro_region, 'Не определено') AS macro_region,
                COALESCE(d.genre, 'Не определено') AS genre,
                f.views_count * COALESCE(bd.weight, 1.0) AS weighted_views
            FROM fact_interest_daily AS f
            JOIN dim_book AS b ON b.book_id = f.book_id
            LEFT JOIN bridge_book_direction AS bd ON bd.book_id = b.book_id
            LEFT JOIN dim_direction AS d ON d.direction_id = bd.direction_id
            WHERE {where}
        )
        SELECT
            CASE
                WHEN GROUPING(book_id) = 0 THEN 'book'
                WHEN GROUPING(genre) = 0 THEN 'genre'
                WHEN GROUPING(macro_region) = 0 THEN 'region'
                ELSE 'total'
            END AS level,
            macro_region,
            genre,
            book_id,
            title,
            SUM(weighted_views) AS views_count,
            COUNT(DISTINCT book_id) AS books
        FROM aggregated
        GROUP BY GROUPING SETS (
            (macro_region, genre, book_id, title),
            (macro_region, genre),
            (macro_region),
            ()
        )
        ORDER BY level, macro_region, genre, views_count DESC
    """
    return db.query(sql, params)


def drill_down(
    db: OlapDatabase,
    direction_id: str,
    date_from: DateLike = None,
    date_to: DateLike = None,
    limit: int | None = None,
    include_service: bool = False,
    trend_only: bool = False,
) -> list[dict[str, Any]]:
    """Drill-down: от направления к конкретным книгам."""
    conditions, params = _date_filter("f", date_from, date_to)
    conditions.insert(0, "bd.direction_id = ?")
    params.insert(0, direction_id)
    if not include_service:
        conditions.append("COALESCE(b.quality_status, 'ok') = 'ok'")
    if trend_only:
        conditions.append(
            """
            EXISTS (
                SELECT 1 FROM mart_book_trend AS mt
                WHERE mt.book_id = b.book_id
                  AND mt.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
            )
            """
        )
    where = " AND ".join(conditions)
    sql = f"""
        SELECT
            b.book_id,
            b.title,
            b.first_published_year,
            COALESCE(b.quality_status, 'ok') AS quality_status,
            EXISTS (
                SELECT 1 FROM mart_book_trend AS mt
                WHERE mt.book_id = b.book_id
                  AND mt.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
            ) AS in_trend,
            SUM(f.views_count * bd.weight) AS views_count,
            SUM(f.mentions_count * bd.weight) AS mentions_count,
            MAX(f.z_score_30) AS z_score_30,
            MAX(f.accel_7_30) AS accel_7_30
        FROM fact_interest_daily AS f
        JOIN dim_book AS b ON b.book_id = f.book_id
        JOIN bridge_book_direction AS bd ON bd.book_id = b.book_id
        WHERE {where}
        GROUP BY b.book_id, b.title, b.first_published_year, b.quality_status
        ORDER BY views_count DESC, b.title
    """
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    rows = db.query(sql, params)
    total = sum(float(row["views_count"] or 0) for row in rows)
    for row in rows:
        row["share"] = round(float(row["views_count"] or 0) / total, 4) if total else 0.0
    return rows


def book_series(
    db: OlapDatabase,
    book_id: str,
    date_from: DateLike = None,
    date_to: DateLike = None,
) -> list[dict[str, Any]]:
    """Drill-down до дневного ряда книги (агрегация по источникам)."""
    conditions, params = _date_filter("f", date_from, date_to)
    conditions.insert(0, "f.book_id = ?")
    params.insert(0, book_id)
    where = " AND ".join(conditions)
    sql = f"""
        SELECT
            f.date_id,
            SUM(f.views_count) AS views_count,
            SUM(f.mentions_count) AS mentions_count,
            MAX(f.z_score_30) AS z_score_30,
            MAX(f.accel_7_30) AS accel_7_30
        FROM fact_interest_daily AS f
        WHERE {where}
        GROUP BY f.date_id
        ORDER BY f.date_id
    """
    return db.query(sql, params)


def book_series_sources(
    db: OlapDatabase,
    book_id: str,
    date_from: DateLike = None,
    date_to: DateLike = None,
) -> list[dict[str, Any]]:
    """Источники, реально давшие ненулевые точки дневного ряда книги."""
    conditions, params = _date_filter("f", date_from, date_to)
    conditions.insert(0, "f.book_id = ?")
    params.insert(0, book_id)
    where = " AND ".join(conditions)
    sql = f"""
        SELECT DISTINCT s.source_id, s.name, s.contour, s.metric_type
        FROM fact_interest_daily AS f
        JOIN dim_source AS s ON s.source_id = f.source_id
        WHERE {where} AND (f.views_count > 0 OR f.mentions_count > 0)
        ORDER BY s.source_id
    """
    return db.query(sql, params)


def trend_ranking(
    db: OlapDatabase,
    date_from: DateLike = None,
    date_to: DateLike = None,
    contour: str | None = None,
    limit: int = 100,
) -> list[dict[str, Any]]:
    """Кандидаты в тренды по материализованным Z_30 и A_7/30."""
    conditions, params = _date_filter("f", date_from, date_to)
    if contour:
        conditions.append("s.contour = ?")
        params.append(contour)
    where = " AND ".join(conditions) if conditions else "TRUE"
    sql = f"""
        SELECT
            b.book_id,
            b.title,
            b.age_category,
            b.first_published_year,
            SUM(f.views_count) AS views_count,
            AVG(f.z_score_30) AS z_score_30,
            MAX(f.accel_7_30) AS accel_7_30
        FROM fact_interest_daily AS f
        JOIN dim_book AS b ON b.book_id = f.book_id
        JOIN dim_source AS s ON s.source_id = f.source_id
        WHERE {where}
        GROUP BY b.book_id, b.title, b.age_category, b.first_published_year
        ORDER BY z_score_30 DESC NULLS LAST, accel_7_30 DESC NULLS LAST
        LIMIT ?
    """
    params.append(limit)
    return db.query(sql, params)


def source_health(
    db: OlapDatabase,
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Статусы источников последнего запуска ETL."""
    if run_id is None:
        run_id = db.scalar("SELECT run_id FROM etl_run ORDER BY started_at DESC LIMIT 1")
    if not run_id:
        return []
    return db.query(
        """
        SELECT run_id, source_id, status, requests, errors, message
        FROM source_status
        WHERE run_id = ?
        ORDER BY source_id
        """,
        [run_id],
    )


def books_in_direction(
    db: OlapDatabase,
    direction_id: str,
) -> list[dict[str, Any]]:
    """Список книг направления без агрегации — удобно для проверок."""
    return db.query(
        """
        SELECT bd.book_id, b.title, bd.weight, d.macro_region, d.genre, d.form
        FROM bridge_book_direction AS bd
        JOIN dim_book AS b ON b.book_id = bd.book_id
        JOIN dim_direction AS d ON d.direction_id = bd.direction_id
        WHERE bd.direction_id = ?
        ORDER BY b.title
        """,
        [direction_id],
    )
