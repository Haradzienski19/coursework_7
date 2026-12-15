from datetime import date

from src.collectors.models import BookMetadata, CollectorStats
from src.olap.db import OlapDatabase
from src.olap.etl import (
    date_rows,
    ensure_dates,
    ensure_sources,
    fact_row,
    finish_run,
    load_books,
    load_candidates,
    load_facts,
    record_source_status,
    snapshot_summary,
    start_run,
)


def _book(
    book_id: str = "wd:Q1",
    title: str = "Дюна",
    year: int | None = 1965,
    country: str | None = "США",
    genres: tuple[str, ...] = ("научная фантастика", "роман"),
    sitelinks: dict[str, str] | None = None,
) -> BookMetadata:
    return BookMetadata(
        book_id=book_id,
        title=title,
        discovery_source="wikidata_recent",
        author_id="wd:Q443",
        author_name="Фрэнк Герберт",
        author_country=country,
        first_published_year=year,
        wikidata_id=book_id.replace("wd:", ""),
        genres=genres,
        sitelinks=sitelinks or {"ru": "Дюна (роман)", "en": "Dune (novel)"},
    )


def test_load_books_creates_dimensions() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    try:
        load_books(db, [_book()], today=date(2024, 6, 1))
        book = db.query("SELECT * FROM dim_book")[0]
        assert book["title"] == "Дюна"
        assert book["age_category"] == "classic"
        assert book["has_ru_translation"] is True
        assert book["author_id"] == "wd:Q443"

        authors = db.query("SELECT * FROM dim_author")
        assert authors[0]["name"] == "Фрэнк Герберт"
        assert authors[0]["awards"] == []

        directions = db.query("SELECT * FROM dim_direction ORDER BY genre")
        assert {row["genre"] for row in directions} == {"научная фантастика", "роман"}
        assert {row["macro_region"] for row in directions} == {"Северная Америка"}

        bridge = db.query("SELECT * FROM bridge_book_direction")
        assert len(bridge) == 2
        assert sum(row["weight"] for row in bridge) == 1.0
    finally:
        db.close()


def test_load_books_handles_missing_genres_and_year() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    try:
        load_books(db, [_book(book_id="wd:Q2", year=None, genres=())])
        book = db.query("SELECT * FROM dim_book")[0]
        assert book["age_category"] == "unknown"
        assert db.query("SELECT genre FROM dim_direction")[0]["genre"] == "Не определено"
    finally:
        db.close()


def test_load_books_is_idempotent() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    try:
        load_books(db, [_book()])
        load_books(db, [_book(title="Дюна (издание 2)")])
        assert db.scalar("SELECT COUNT(*) FROM dim_book") == 1
        assert db.scalar("SELECT COUNT(*) FROM bridge_book_direction") == 2
        assert db.query("SELECT title FROM dim_book")[0]["title"] == "Дюна (издание 2)"
    finally:
        db.close()


def test_load_facts_is_idempotent() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    try:
        ensure_sources(db)
        ensure_dates(db, date(2024, 1, 1), date(2024, 1, 2))
        db.execute(
            "INSERT INTO dim_book (book_id, title, discovery_source) VALUES ('b1','К','test')"
        )
        load_facts(db, [fact_row(20240101, "b1", "wikimedia_ru", 10)])
        load_facts(db, [fact_row(20240101, "b1", "wikimedia_ru", 99)])
        rows = db.query("SELECT views_count FROM fact_interest_daily")
        assert len(rows) == 1
        assert rows[0]["views_count"] == 99
    finally:
        db.close()


def test_run_tracking_and_source_status() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    try:
        run_id = start_run(db, {"days": 30})
        stats = CollectorStats(source_id="wikimedia_ru", requests=5, errors=1, status="degraded")
        record_source_status(db, run_id, [stats])
        finish_run(db, run_id, "ok", books_loaded=3, fact_rows=10)

        run = db.query("SELECT * FROM etl_run WHERE run_id = ?", [run_id])[0]
        assert run["status"] == "ok"
        assert run["books_loaded"] == 3
        statuses = db.query("SELECT * FROM source_status WHERE run_id = ?", [run_id])
        assert statuses[0]["status"] == "degraded"
    finally:
        db.close()


def test_load_candidates_and_summary() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    try:
        ensure_sources(db)
        ensure_dates(db, date(2024, 1, 1), date(2024, 1, 1))
        load_books(db, [_book()])
        load_candidates(
            db,
            [
                {
                    "book_id": "wd:Q1",
                    "title": "Дюна",
                    "author_name": "Фрэнк Герберт",
                    "discovery_source": "wikidata_recent",
                    "discovery_detail": None,
                    "score": None,
                }
            ],
        )
        load_facts(db, [fact_row(20240101, "wd:Q1", "wikimedia_ru", 10)])
        summary = snapshot_summary(db)
        assert summary["books_with_series"] == 1
        assert summary["fact_rows"] == 1
        assert summary["zero_view_share"] == 0.0
        assert summary["date_min"] == 20240101
    finally:
        db.close()


def test_date_rows_month_boundaries() -> None:
    rows = date_rows(date(2024, 12, 30), date(2025, 1, 2))
    assert [row["year"] for row in rows] == [2024, 2024, 2025, 2025]
    assert [row["quarter"] for row in rows] == [4, 4, 1, 1]
