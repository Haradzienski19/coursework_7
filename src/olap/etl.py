"""Загрузка измерений и фактов «Звезды» из нормализованных данных коллекторов."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterable, Sequence
from datetime import date, datetime, timedelta
from typing import Any

from src.collectors.models import BookMetadata, CollectorStats
from src.olap.db import OlapDatabase
from src.olap.quality import assess_metadata
from src.olap.transform import age_category, direction_id, macro_region
from src.utils.urls import clean_label, normalize_url

LOGGER = logging.getLogger(__name__)

DEFAULT_SOURCES: tuple[dict[str, str], ...] = (
    {
        "source_id": "wikimedia_ru",
        "name": "Wikimedia Pageviews RU",
        "contour": "RU",
        "metric_type": "pageviews",
        "base_url": "https://ru.wikipedia.org",
        "language": "ru",
    },
    {
        "source_id": "wikimedia_en",
        "name": "Wikimedia Pageviews EN",
        "contour": "World",
        "metric_type": "pageviews",
        "base_url": "https://en.wikipedia.org",
        "language": "en",
    },
    {
        "source_id": "wikimedia_ja",
        "name": "Wikimedia Pageviews JA",
        "contour": "World",
        "metric_type": "pageviews",
        "base_url": "https://ja.wikipedia.org",
        "language": "ja",
    },
    {
        "source_id": "wikimedia_es",
        "name": "Wikimedia Pageviews ES",
        "contour": "World",
        "metric_type": "pageviews",
        "base_url": "https://es.wikipedia.org",
        "language": "es",
    },
    {
        "source_id": "wikimedia_fr",
        "name": "Wikimedia Pageviews FR",
        "contour": "World",
        "metric_type": "pageviews",
        "base_url": "https://fr.wikipedia.org",
        "language": "fr",
    },
    {
        "source_id": "wikimedia_de",
        "name": "Wikimedia Pageviews DE",
        "contour": "World",
        "metric_type": "pageviews",
        "base_url": "https://de.wikipedia.org",
        "language": "de",
    },
    {
        "source_id": "fantlab",
        "name": "Фантлаб",
        "contour": "RU",
        "metric_type": "mentions",
        "base_url": "https://fantlab.ru",
        "language": "ru",
    },
    {
        "source_id": "fantlab_popular",
        "name": "Фантлаб — популярное",
        "contour": "RU",
        "metric_type": "mentions",
        "base_url": "https://fantlab.ru/rating/work/popular",
        "language": "ru",
    },
    {
        "source_id": "labirint",
        "name": "Лабиринт",
        "contour": "RU",
        "metric_type": "mentions",
        "base_url": "https://www.labirint.ru",
        "language": "ru",
    },
    {
        "source_id": "labirint_new",
        "name": "Лабиринт — новинки",
        "contour": "RU",
        "metric_type": "mentions",
        "base_url": "https://www.labirint.ru/new/",
        "language": "ru",
    },
    {
        "source_id": "livelib",
        "name": "LiveLib",
        "contour": "RU",
        "metric_type": "mentions",
        "base_url": "https://www.livelib.ru",
        "language": "ru",
    },
    {
        "source_id": "rss",
        "name": "Экспертные RSS-обзоры",
        "contour": "RU",
        "metric_type": "mentions",
        "base_url": "rss",
        "language": "ru",
    },
)


def date_row(value: date) -> dict[str, Any]:
    iso = value.isocalendar()
    return {
        "date_id": value.year * 10000 + value.month * 100 + value.day,
        "full_date": value.isoformat(),
        "year": value.year,
        "quarter": (value.month - 1) // 3 + 1,
        "month": value.month,
        "iso_week": iso.week,
        "day_of_week": iso.weekday,
    }


def date_rows(start: date, end: date) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    current = start
    while current <= end:
        rows.append(date_row(current))
        current += timedelta(days=1)
    return rows


def ensure_sources(
    db: OlapDatabase,
    sources: Sequence[dict[str, str]] = DEFAULT_SOURCES,
) -> int:
    return db.insert_rows("dim_source", sources, key_columns=["source_id"])


def ensure_dates(db: OlapDatabase, start: date, end: date) -> int:
    return db.insert_rows("dim_date", date_rows(start, end), key_columns=["date_id"])


def load_books(
    db: OlapDatabase,
    books: Iterable[BookMetadata],
    today: date | None = None,
) -> int:
    """Загружает книги, авторов, направления и связи книга-направление."""
    current_date = today or date.today()
    book_rows: list[dict[str, Any]] = []
    author_rows: dict[str, dict[str, Any]] = {}
    direction_rows: dict[str, dict[str, Any]] = {}
    bridge_rows: dict[tuple[str, str], dict[str, Any]] = {}

    for book in books:
        if book.author_id and book.author_id not in author_rows:
            author_rows[book.author_id] = {
                "author_id": book.author_id,
                "name": clean_label(book.author_name, "автор не указан") or "автор не указан",
                "country": book.author_country,
                "era": None,
                "awards": list(book.awards),
            }

        verdict = assess_metadata(book)
        genres = tuple(book.genres) or ("Не определено",)
        region = macro_region(book.author_country)
        selected_genres = genres[:3]
        weight = round(1 / len(selected_genres), 4)

        for genre in selected_genres:
            key = direction_id(region, genre, book.form)
            direction_rows[key] = {
                "direction_id": key,
                "macro_region": region,
                "genre": genre,
                "form": book.form,
                "tag": None,
            }
            bridge_rows[(book.book_id, key)] = {
                "book_id": book.book_id,
                "direction_id": key,
                "weight": weight,
            }

        book_rows.append(
            {
                "book_id": book.book_id,
                "title": book.title,
                "original_title": None,
                "original_language": book.original_language,
                "has_ru_translation": "ru" in book.sitelinks,
                "first_published_year": book.first_published_year,
                "inception_year": book.inception_year,
                "year_basis": book.year_basis
                or ("publication" if book.first_published_year is not None else "unknown"),
                "age_category": age_category(book.first_published_year, current_date),
                "author_id": book.author_id,
                "wikidata_id": book.wikidata_id,
                "openlibrary_id": book.openlibrary_id,
                "wikipedia_url_ru": normalize_url(book.wikipedia_url_ru),
                "wikipedia_url_en": normalize_url(book.wikipedia_url_en),
                "discovery_source": book.discovery_source,
                "quality_status": verdict.status,
                "quality_reason": verdict.reason,
            }
        )

    loaded = db.insert_rows("dim_author", author_rows.values(), key_columns=["author_id"])
    db.insert_rows("dim_direction", direction_rows.values(), key_columns=["direction_id"])
    db.insert_rows(
        "bridge_book_direction", bridge_rows.values(), key_columns=["book_id", "direction_id"]
    )
    loaded += db.insert_rows("dim_book", book_rows, key_columns=["book_id"])
    LOGGER.info(
        "Загружено книг: %s, авторов: %s, направлений: %s",
        len(book_rows),
        len(author_rows),
        len(direction_rows),
    )
    return loaded


def load_candidates(
    db: OlapDatabase,
    candidates: Iterable[dict[str, Any]],
) -> int:
    return db.insert_rows(
        "stg_candidate",
        candidates,
        key_columns=["book_id", "discovery_source"],
    )


def fact_row(
    date_id: int,
    book_id: str,
    source_id: str,
    views_count: int = 0,
    mentions_count: int = 0,
) -> dict[str, Any]:
    return {
        "date_id": date_id,
        "book_id": book_id,
        "source_id": source_id,
        "views_count": views_count,
        "mentions_count": mentions_count,
        "avg_rating": None,
        "sentiment_pos_share": None,
        "sentiment_neg_share": None,
        "z_score_30": None,
        "accel_7_30": None,
    }


def load_facts(db: OlapDatabase, rows: Sequence[dict[str, Any]]) -> int:
    return db.insert_rows(
        "fact_interest_daily",
        rows,
        key_columns=["date_id", "book_id", "source_id"],
    )


def start_run(db: OlapDatabase, params: dict[str, Any]) -> str:
    run_id = f"run:{datetime.now().strftime('%Y%m%dT%H%M%S')}:{uuid.uuid4().hex[:6]}"
    db.execute(
        """
        INSERT INTO etl_run (run_id, started_at, params, status)
        VALUES (?, current_timestamp, ?, 'running')
        """,
        [run_id, json.dumps(params, ensure_ascii=False)],
    )
    return run_id


def finish_run(
    db: OlapDatabase,
    run_id: str,
    status: str,
    books_loaded: int,
    fact_rows: int,
    notes: str | None = None,
) -> None:
    db.execute(
        """
        UPDATE etl_run
        SET finished_at = current_timestamp,
            status = ?,
            books_loaded = ?,
            fact_rows = ?,
            notes = ?
        WHERE run_id = ?
        """,
        [status, books_loaded, fact_rows, notes, run_id],
    )


def record_source_status(
    db: OlapDatabase,
    run_id: str,
    stats: Iterable[CollectorStats],
) -> None:
    db.insert_rows(
        "source_status",
        [
            {
                "run_id": run_id,
                "source_id": item.source_id,
                "status": item.status,
                "requests": item.requests,
                "errors": item.errors,
                "message": item.message,
            }
            for item in stats
        ],
        key_columns=["run_id", "source_id"],
    )


def snapshot_summary(db: OlapDatabase) -> dict[str, Any]:
    """Ключевые показатели снимка для манифеста и проверки критериев."""
    return {
        "books": int(db.scalar("SELECT COUNT(*) FROM dim_book") or 0),
        "books_with_series": int(
            db.scalar("SELECT COUNT(DISTINCT book_id) FROM fact_interest_daily") or 0
        ),
        "fact_rows": int(db.scalar("SELECT COUNT(*) FROM fact_interest_daily") or 0),
        "directions": int(db.scalar("SELECT COUNT(*) FROM dim_direction") or 0),
        "sources": int(db.scalar("SELECT COUNT(*) FROM dim_source") or 0),
        "date_min": db.scalar("SELECT MIN(date_id) FROM fact_interest_daily"),
        "date_max": db.scalar("SELECT MAX(date_id) FROM fact_interest_daily"),
        "zero_view_share": round(
            float(
                db.scalar(
                    """
                    SELECT CASE WHEN COUNT(*) = 0 THEN 0
                    ELSE SUM(CASE WHEN views_count = 0 THEN 1 ELSE 0 END) * 1.0 / COUNT(*)
                    END
                    FROM fact_interest_daily
                    """
                )
                or 0
            ),
            4,
        ),
    }
