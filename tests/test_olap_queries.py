from datetime import date, datetime

import pytest

from src.olap.db import OlapDatabase
from src.olap.queries import (
    book_series,
    books_in_direction,
    dice_directions,
    drill_down,
    rollup_directions,
    slice_contour,
    source_health,
    to_date_id,
    trend_ranking,
)


def test_to_date_id_supports_common_types() -> None:
    assert to_date_id(None) is None
    assert to_date_id(20240102) == 20240102
    assert to_date_id(date(2024, 1, 2)) == 20240102
    assert to_date_id(datetime(2024, 1, 2, 15, 30)) == 20240102
    assert to_date_id("2024-01-02") == 20240102
    with pytest.raises(TypeError):
        to_date_id(object())  # type: ignore[arg-type]


def test_slice_contour_ru(olap_db: OlapDatabase) -> None:
    rows = slice_contour(olap_db, "RU")
    by_book = {row["book_id"]: row for row in rows}
    assert set(by_book) == {"b1", "b2"}
    assert by_book["b1"]["views_count"] == 600
    assert by_book["b1"]["mentions_count"] == 5
    assert by_book["b2"]["views_count"] == 150
    assert by_book["b1"]["points"] == 4


def test_slice_contour_world_and_dates(olap_db: OlapDatabase) -> None:
    rows = slice_contour(olap_db, "World", date_from=20240102, date_to=20240103)
    assert [row["book_id"] for row in rows] == ["b3"]
    assert rows[0]["views_count"] == 50


def test_slice_unknown_contour_is_empty(olap_db: OlapDatabase) -> None:
    assert slice_contour(olap_db, "Mars") == []


def test_slice_limit(olap_db: OlapDatabase) -> None:
    assert len(slice_contour(olap_db, "RU", limit=1)) == 1


def test_dice_by_genre(olap_db: OlapDatabase) -> None:
    rows = dice_directions(olap_db, genres=["роман"])
    assert [row["book_id"] for row in rows] == ["b1", "b2"]
    assert rows[0]["views_count"] == 600
    assert rows[0]["genre"] == "роман"


def test_dice_by_region_and_year(olap_db: OlapDatabase) -> None:
    rows = dice_directions(olap_db, macro_regions=["Россия"], year_from=2015)
    assert [row["book_id"] for row in rows] == ["b1"]

    rows = dice_directions(olap_db, year_from=2015)
    assert {row["book_id"] for row in rows} == {"b1", "b3"}


def test_dice_respects_dates(olap_db: OlapDatabase) -> None:
    rows = dice_directions(olap_db, date_from=20240103, date_to=20240103)
    by_book = {row["book_id"]: row for row in rows}
    assert by_book["b1"]["views_count"] == 300
    assert by_book["b2"]["views_count"] == 50


def test_rollup_levels_and_totals(olap_db: OlapDatabase) -> None:
    rows = rollup_directions(olap_db)
    levels = [row["level"] for row in rows]
    assert levels.count("book") == 3
    assert levels.count("genre") == 2
    assert levels.count("region") == 2
    assert levels.count("total") == 1

    total = next(row for row in rows if row["level"] == "total")
    assert total["views_count"] == 810
    assert total["books"] == 3

    genre_novel = next(row for row in rows if row["level"] == "genre" and row["genre"] == "роман")
    assert genre_novel["views_count"] == 750


def test_drill_down_shares(olap_db: OlapDatabase) -> None:
    rows = drill_down(olap_db, "d_ru_novel")
    by_book = {row["book_id"]: row for row in rows}
    assert by_book["b1"]["views_count"] == 600
    assert by_book["b2"]["views_count"] == 150
    assert by_book["b1"]["share"] == pytest.approx(0.8)
    assert by_book["b2"]["share"] == pytest.approx(0.2)
    assert sum(row["share"] for row in rows) == pytest.approx(1.0)


def test_drill_down_unknown_direction(olap_db: OlapDatabase) -> None:
    assert drill_down(olap_db, "missing") == []


def test_book_series(olap_db: OlapDatabase) -> None:
    rows = book_series(olap_db, "b1")
    assert [row["date_id"] for row in rows] == [20240101, 20240102, 20240103]
    assert [row["views_count"] for row in rows] == [100, 200, 300]
    assert rows[-1]["mentions_count"] == 0

    narrowed = book_series(olap_db, "b1", date_from=20240102)
    assert len(narrowed) == 2


def test_trend_ranking_orders_by_z(olap_db: OlapDatabase) -> None:
    rows = trend_ranking(olap_db)
    assert [row["book_id"] for row in rows][:2] == ["b3", "b1"]
    assert rows[0]["z_score_30"] == pytest.approx(1.766666, abs=1e-4)


def test_trend_ranking_contour_filter(olap_db: OlapDatabase) -> None:
    rows = trend_ranking(olap_db, contour="RU")
    assert [row["book_id"] for row in rows] == ["b1", "b2"]


def test_source_health_uses_latest_run(olap_db: OlapDatabase) -> None:
    rows = source_health(olap_db)
    by_source = {row["source_id"]: row for row in rows}
    assert by_source["wikimedia_ru"]["status"] == "ok"
    assert by_source["fantlab"]["status"] == "degraded"
    assert by_source["fantlab"]["errors"] == 2


def test_books_in_direction(olap_db: OlapDatabase) -> None:
    rows = books_in_direction(olap_db, "d_world_poetry")
    assert [row["book_id"] for row in rows] == ["b3"]
    assert rows[0]["form"] == "поэзия"
