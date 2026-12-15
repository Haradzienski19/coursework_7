from collections.abc import Iterator
from datetime import date, timedelta

import pytest

from src.olap.db import OlapDatabase
from src.trends import detect_trends

START = date(2024, 1, 1)
DAYS = 180
END = START + timedelta(days=DAYS - 1)


def _date_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for offset in range(DAYS):
        current = START + timedelta(days=offset)
        iso = current.isocalendar()
        rows.append(
            {
                "date_id": current.year * 10000 + current.month * 100 + current.day,
                "full_date": current.isoformat(),
                "year": current.year,
                "quarter": (current.month - 1) // 3 + 1,
                "month": current.month,
                "iso_week": iso.week,
                "day_of_week": iso.weekday,
            }
        )
    return rows


def _series(book_id: str, source_id: str, views: list[int]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for offset, value in enumerate(views):
        current = START + timedelta(days=offset)
        rows.append(
            {
                "date_id": current.year * 10000 + current.month * 100 + current.day,
                "book_id": book_id,
                "source_id": source_id,
                "views_count": value,
                "mentions_count": 0,
                "z_score_30": None,
                "accel_7_30": None,
            }
        )
    return rows


def _step(base: int, middle: int, tail: int) -> list[int]:
    return [base] * 150 + [middle] * 23 + [tail] * 7


def _long_step(base: int, tail: int) -> list[int]:
    return [base] * 150 + [tail] * 30


def seed_trends(db: OlapDatabase) -> None:
    db.insert_rows("dim_date", _date_rows(), key_columns=["date_id"])
    db.insert_rows(
        "dim_author",
        [{"author_id": "a1", "name": "Автор", "country": "Россия", "era": None}],
        key_columns=["author_id"],
    )
    db.insert_rows(
        "dim_book",
        [
            {
                "book_id": "b_new",
                "title": "Свежая новинка",
                "first_published_year": 2025,
                "inception_year": 2025,
                "year_basis": "publication",
                "age_category": "new",
                "author_id": "a1",
                "wikidata_id": "Qnew",
                "discovery_source": "wikidata_recent_en",
            },
            {
                "book_id": "b_second",
                "title": "Классика с волной",
                "first_published_year": 1950,
                "inception_year": 1950,
                "year_basis": "publication",
                "age_category": "classic",
                "author_id": "a1",
                "wikidata_id": "Qsecond",
                "discovery_source": "nobel",
            },
            {
                "book_id": "b_early",
                "title": "Ранний сигнал",
                "first_published_year": None,
                "inception_year": None,
                "year_basis": "unknown",
                "age_category": "unknown",
                "author_id": "a1",
                "wikidata_id": "Qearly",
                "discovery_source": "wikidata_literary_en",
            },
            {
                "book_id": "b_stable",
                "title": "Стабильный фон",
                "first_published_year": 1940,
                "inception_year": 1940,
                "year_basis": "publication",
                "age_category": "classic",
                "author_id": "a1",
                "wikidata_id": "Qstable",
                "discovery_source": "wikidata_literary_ru",
            },
        ],
        key_columns=["book_id"],
    )
    db.insert_rows(
        "dim_source",
        [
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
        ],
        key_columns=["source_id"],
    )
    db.insert_rows(
        "dim_direction",
        [
            {
                "direction_id": "d1",
                "macro_region": "Россия",
                "genre": "роман",
                "form": "проза",
                "tag": None,
            },
            {
                "direction_id": "d2",
                "macro_region": "США",
                "genre": "проза",
                "form": "проза",
                "tag": None,
            },
        ],
        key_columns=["direction_id"],
    )
    db.insert_rows(
        "bridge_book_direction",
        [
            {"book_id": "b_new", "direction_id": "d1", "weight": 1.0},
            {"book_id": "b_second", "direction_id": "d1", "weight": 1.0},
            {"book_id": "b_early", "direction_id": "d2", "weight": 1.0},
            {"book_id": "b_stable", "direction_id": "d2", "weight": 1.0},
        ],
        key_columns=["book_id", "direction_id"],
    )
    rows: list[dict[str, object]] = []
    rows.extend(_series("b_new", "wikimedia_en", _step(1, 30, 120)))
    rows.extend(_series("b_second", "wikimedia_ru", _long_step(1, 60)))
    rows.extend(_series("b_early", "wikimedia_ru", [20] * DAYS))
    rows.extend(_series("b_early", "wikimedia_en", _step(20, 30, 95)))
    rows.extend(_series("b_stable", "wikimedia_en", [300] * DAYS))
    db.insert_rows("fact_interest_daily", rows, key_columns=["date_id", "book_id", "source_id"])


@pytest.fixture()
def trends_db() -> Iterator[OlapDatabase]:
    db = OlapDatabase(":memory:")
    db.initialize()
    seed_trends(db)
    try:
        yield db
    finally:
        db.close()


def _as_of() -> int:
    return END.year * 10000 + END.month * 100 + END.day


def test_detector_classifies_all_streams(trends_db: OlapDatabase) -> None:
    report = detect_trends(trends_db, as_of=_as_of(), run_id="run-1", write_marts=True)
    by_id = {signal.book_id: signal for signal in report.signals}

    assert by_id["b_new"].stream == "new_wave"
    assert by_id["b_second"].stream == "second_wave"
    assert by_id["b_early"].stream == "rising_early"
    assert "b_stable" not in by_id
    assert report.stats["books_scanned"] == 4
    assert report.stream_counts() == {"new_wave": 1, "second_wave": 1, "rising_early": 1}


def test_nobel_is_overlay_flag(trends_db: OlapDatabase) -> None:
    report = detect_trends(trends_db, as_of=_as_of(), run_id="run-1", write_marts=False)
    by_id = {signal.book_id: signal for signal in report.signals}
    assert "nobel_case" in by_id["b_second"].flags
    assert [case.book_id for case in report.nobel_cases] == ["b_second"]
    assert report.nobel_cases[0].stream == "second_wave"


def test_directions_aggregate_multiple_books(trends_db: OlapDatabase) -> None:
    report = detect_trends(trends_db, as_of=_as_of(), run_id="run-1", write_marts=False)
    directions = {item.direction_id: item for item in report.directions}
    assert set(directions) == {"d1"}
    assert directions["d1"].trend_books == 2
    assert set(directions["d1"].top_book_ids) == {"b_new", "b_second"}


def test_marts_are_written_and_idempotent(trends_db: OlapDatabase) -> None:
    first = detect_trends(trends_db, as_of=_as_of(), run_id="run-1", write_marts=True)
    detect_trends(trends_db, as_of=_as_of(), run_id="run-1", write_marts=True)

    assert trends_db.scalar("SELECT COUNT(*) FROM trend_run") == 1
    assert trends_db.scalar("SELECT COUNT(*) FROM mart_book_trend") == len(first.signals)
    assert trends_db.scalar("SELECT COUNT(*) FROM mart_direction_trend") == len(first.directions)
    assert (
        trends_db.scalar(
            "SELECT COUNT(*) FROM mart_book_trend AS m "
            "LEFT JOIN dim_book AS b ON b.book_id = m.book_id WHERE b.book_id IS NULL"
        )
        == 0
    )


def test_report_serializes_with_limit(trends_db: OlapDatabase) -> None:
    report = detect_trends(trends_db, as_of=_as_of(), run_id="run-1", write_marts=False)
    payload = report.to_dict(top=2)
    assert len(payload["signals"]) == 2
    assert payload["stream_counts"]["new_wave"] == 1
    assert payload["nobel_cases"][0]["book_id"] == "b_second"
