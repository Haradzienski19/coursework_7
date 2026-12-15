"""Эндпоинты OLAP-операций: Slice, Dice, Roll-up, Drill-down."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Query

from src.api.deps import DbDep
from src.api.schemas import (
    DiceResponse,
    RollupResponse,
    SeriesResponse,
    SliceResponse,
)
from src.olap.queries import (
    book_series,
    book_series_sources,
    dice_directions,
    rollup_directions,
    slice_contour,
)

router = APIRouter(tags=["olap"])

DateQuery = Annotated[str | None, Query(description="Дата YYYY-MM-DD")]


@router.get("/api/olap/rollup", response_model=RollupResponse)
def olap_rollup(
    db: DbDep,
    date_from: DateQuery = None,
    date_to: DateQuery = None,
) -> RollupResponse:
    rows = rollup_directions(db, date_from, date_to)
    items = [
        {
            "level": str(row["level"]),
            "macro_region": row.get("macro_region"),
            "genre": row.get("genre"),
            "book_id": row.get("book_id"),
            "title": row.get("title"),
            "views_count": float(row.get("views_count") or 0.0),
            "books": int(row.get("books") or 0),
        }
        for row in rows
    ]
    levels = list(dict.fromkeys(item["level"] for item in items))
    return RollupResponse(levels=levels, count=len(items), items=items)


@router.get("/api/olap/slice", response_model=SliceResponse)
def olap_slice(
    db: DbDep,
    contour: Annotated[Literal["RU", "World"], Query(description="Контур источников")],
    date_from: DateQuery = None,
    date_to: DateQuery = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> SliceResponse:
    rows = slice_contour(db, contour, date_from, date_to, limit=limit)
    items = [
        {
            "book_id": str(row["book_id"]),
            "title": str(row["title"]),
            "age_category": row.get("age_category"),
            "views_count": float(row.get("views_count") or 0.0),
            "mentions_count": row.get("mentions_count"),
            "z_score_30": row.get("z_score_30"),
            "accel_7_30": row.get("accel_7_30"),
            "points": int(row.get("points") or 0),
        }
        for row in rows
    ]
    return SliceResponse(contour=contour, count=len(items), items=items)


@router.get("/api/olap/dice", response_model=DiceResponse)
def olap_dice(
    db: DbDep,
    region: Annotated[list[str] | None, Query(description="Макрорегион")] = None,
    genre: Annotated[list[str] | None, Query(description="Жанр")] = None,
    year_from: Annotated[int | None, Query()] = None,
    year_to: Annotated[int | None, Query()] = None,
    date_from: DateQuery = None,
    date_to: DateQuery = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> DiceResponse:
    rows = dice_directions(
        db,
        macro_regions=region,
        genres=genre,
        year_from=year_from,
        year_to=year_to,
        date_from=date_from,
        date_to=date_to,
        limit=limit,
    )
    items = [
        {
            "book_id": str(row["book_id"]),
            "title": str(row["title"]),
            "first_published_year": row.get("first_published_year"),
            "macro_region": row.get("macro_region"),
            "genre": row.get("genre"),
            "form": row.get("form"),
            "views_count": float(row.get("views_count") or 0.0),
            "mentions_count": row.get("mentions_count"),
            "z_score_30": row.get("z_score_30"),
            "accel_7_30": row.get("accel_7_30"),
        }
        for row in rows
    ]
    groups: list[dict[str, object]] = []
    if region:
        groups.append({"dimension": "region", "values": list(region)})
    if genre:
        groups.append({"dimension": "genre", "values": list(genre)})
    return DiceResponse(groups=groups or None, count=len(items), items=items)


@router.get("/api/books/{book_id}/series", response_model=SeriesResponse)
def book_series_endpoint(
    book_id: str,
    db: DbDep,
    date_from: DateQuery = None,
    date_to: DateQuery = None,
) -> SeriesResponse:
    points = book_series(db, book_id, date_from, date_to)
    sources = book_series_sources(db, book_id, date_from, date_to)
    title = db.scalar("SELECT title FROM dim_book WHERE book_id = ?", [book_id])
    mapped = [
        {
            "date_id": int(row["date_id"]),
            "views_count": float(row.get("views_count") or 0.0),
            "mentions_count": row.get("mentions_count"),
            "z_score_30": row.get("z_score_30"),
            "accel_7_30": row.get("accel_7_30"),
        }
        for row in points
    ]
    date_ids = [point["date_id"] for point in mapped]
    metric = _series_metric(sources)
    return SeriesResponse(
        book_id=book_id,
        title=str(title) if title else None,
        unit=_series_unit(metric),
        metric=metric,
        contour=_series_contour(sources),
        date_from=min(date_ids) if date_ids else None,
        date_to=max(date_ids) if date_ids else None,
        sources=[str(row["source_id"]) for row in sources],
        points=mapped,
    )


def _series_metric(sources: list[dict[str, object]]) -> str:
    """Показатель, который реально есть у книги: просмотры страниц или упоминания."""
    metrics = {str(row["metric_type"]) for row in sources}
    if metrics == {"mentions"}:
        return "mentions"
    return "views"


def _series_unit(metric: str) -> str:
    """Единица измерения ряда, совпадающая с отображаемым показателем."""
    if metric == "mentions":
        return "упоминания за день"
    return "просмотры страниц за день (Wikimedia Pageviews)"


def _series_contour(sources: list[dict[str, object]]) -> str:
    """Контур источников ряда: RU, мир или оба."""
    contours = {str(row["contour"]) for row in sources}
    if contours == {"RU"}:
        return "RU"
    if contours == {"World"}:
        return "мир"
    if not contours:
        return "нет данных"
    return "RU + мир"
