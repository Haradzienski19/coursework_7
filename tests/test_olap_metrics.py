from datetime import date, timedelta

import pytest

from src.olap.db import OlapDatabase
from src.olap.etl import date_rows, ensure_dates, ensure_sources, fact_row, load_facts
from src.olap.metrics import compute_interest_metrics


def _series_database(views_low: int = 10, views_high: int = 100, days: int = 40) -> OlapDatabase:
    db = OlapDatabase(":memory:")
    db.initialize()
    ensure_sources(db)
    start = date(2024, 1, 1)
    end = start + timedelta(days=days - 1)
    ensure_dates(db, start, end)
    db.execute(
        "INSERT INTO dim_book (book_id, title, discovery_source) VALUES ('b1', 'Книга', 'test')"
    )
    rows = []
    for index in range(days):
        day = start + timedelta(days=index)
        views = views_low if index < days - 10 else views_high
        rows.append(
            fact_row(day.year * 10000 + day.month * 100 + day.day, "b1", "wikimedia_ru", views)
        )
    load_facts(db, rows)
    return db


def test_compute_metrics_on_rising_series() -> None:
    db = _series_database()
    try:
        updated = compute_interest_metrics(db)
        assert updated == 40
        rows = db.query(
            "SELECT date_id, z_score_30, accel_7_30 FROM fact_interest_daily WHERE book_id='b1' ORDER BY date_id"
        )
        assert all(row["z_score_30"] is not None for row in rows)
        last = rows[-1]
        # mu30 = (20*10 + 10*100)/30 = 40; mu365 = (30*10 + 10*100)/40 = 32.5
        assert last["z_score_30"] > 0
        # mu7 = 100, mu30 = 40, sd30 = sqrt(1800) ≈ 42.43
        assert last["accel_7_30"] == pytest.approx(60 / (1800**0.5), abs=1e-3)
    finally:
        db.close()


def test_compute_metrics_on_flat_series() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    ensure_sources(db)
    ensure_dates(db, date(2024, 1, 1), date(2024, 1, 10))
    db.execute(
        "INSERT INTO dim_book (book_id, title, discovery_source) VALUES ('b1', 'Книга', 'test')"
    )
    start = date(2024, 1, 1)
    load_facts(
        db,
        [
            fact_row(
                (start + timedelta(days=index)).year * 10000
                + (start + timedelta(days=index)).month * 100
                + (start + timedelta(days=index)).day,
                "b1",
                "wikimedia_ru",
                50,
            )
            for index in range(10)
        ],
    )
    try:
        compute_interest_metrics(db)
        values = db.query("SELECT z_score_30, accel_7_30 FROM fact_interest_daily")
        assert all(row["z_score_30"] == pytest.approx(0.0) for row in values)
        assert all(row["accel_7_30"] == pytest.approx(0.0) for row in values)
    finally:
        db.close()


def test_compute_metrics_on_empty_database() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    try:
        assert compute_interest_metrics(db) == 0
    finally:
        db.close()


def test_date_rows_cover_period() -> None:
    rows = date_rows(date(2024, 2, 28), date(2024, 3, 1))
    assert [row["date_id"] for row in rows] == [20240228, 20240229, 20240301]
    assert rows[0]["iso_week"] == 9
    assert rows[0]["quarter"] == 1
    assert rows[0]["day_of_week"] == 3
