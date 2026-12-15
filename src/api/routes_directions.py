"""Эндпоинты вкладки «OLAP-направления»."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from src.api import repository
from src.api.config import ApiSettings
from src.api.deps import DbDep, SettingsDep
from src.api.schemas import (
    DirectionDetailResponse,
    DirectionListResponse,
    DirectionSummary,
)
from src.olap.queries import drill_down

router = APIRouter(tags=["directions"])

LimitQuery = Annotated[int | None, Query(ge=1, le=200)]
ContourQuery = Annotated[str, Query(pattern="^(ru|world|all)$")]


def _resolve_limit(limit: int | None, settings: ApiSettings) -> int:
    return limit if limit is not None else settings.default_limit


@router.get("/api/directions", response_model=DirectionListResponse)
def list_directions(
    db: DbDep,
    settings: SettingsDep,
    limit: LimitQuery = None,
    contour: ContourQuery = "all",
) -> DirectionListResponse:
    items = repository.load_directions(db, _resolve_limit(limit, settings), contour=contour)
    as_of = db.scalar("SELECT MAX(as_of) FROM mart_direction_trend")
    return DirectionListResponse(
        as_of=int(as_of) if as_of is not None else None,
        count=len(items),
        items=items,
    )


@router.get("/api/directions/{direction_id}", response_model=DirectionDetailResponse)
def direction_detail(
    direction_id: str,
    db: DbDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
    trend_only: bool = False,
    include_service: bool = False,
) -> DirectionDetailResponse:
    direction = repository.load_direction(db, direction_id)
    if direction is None:
        raise HTTPException(status_code=404, detail="Направление не найдено в последнем прогоне")
    books = drill_down(
        db,
        direction_id,
        limit=limit,
        trend_only=trend_only,
        include_service=include_service,
    )
    return DirectionDetailResponse(
        direction=DirectionSummary(**direction),
        books=[_book_row(row) for row in books],
    )


def _book_row(row: dict) -> dict:
    return {
        "book_id": str(row["book_id"]),
        "title": str(row["title"]),
        "first_published_year": row.get("first_published_year"),
        "views_count": float(row.get("views_count") or 0.0),
        "mentions_count": row.get("mentions_count"),
        "z_score_30": row.get("z_score_30"),
        "accel_7_30": row.get("accel_7_30"),
        "share": float(row.get("share") or 0.0),
        "in_trend": bool(row.get("in_trend")),
        "quality_status": row.get("quality_status") or "ok",
    }
