"""Эндпоинты вкладок «Тренды сейчас» и «Вскоре взлетит»."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from src.api import repository
from src.api.config import ApiSettings
from src.api.deps import DbDep, SettingsDep
from src.api.schemas import TrendListResponse
from src.trends import STREAM_EARLY, STREAM_LABELS, relevance

router = APIRouter(tags=["trends"])

LimitQuery = Annotated[int | None, Query(ge=1, le=200)]
ContourQuery = Annotated[str, Query(pattern="^(ru|world|all)$")]
SortQuery = Annotated[str, Query(pattern="^(rank|relevance)$")]
GroupQuery = Annotated[str, Query(pattern="^(none|relevance|stream|contour|origin|completeness)$")]


def _resolve_limit(limit: int | None, settings: ApiSettings) -> int:
    return limit if limit is not None else settings.default_limit


def _envelope(
    db: DbDep,
    stream: str,
    items: list[dict],
    contour: str = "all",
    sort: str = "rank",
    group: str = "none",
) -> TrendListResponse:
    run_id = db.scalar("SELECT MAX(run_id) FROM mart_book_trend")
    as_of = db.scalar("SELECT MAX(as_of) FROM mart_book_trend")
    if sort == "relevance":
        items = relevance.sort_by_relevance(items)
    groups = relevance.build_groups(items, group, STREAM_LABELS) if group != "none" else []
    return TrendListResponse(
        as_of=int(as_of) if as_of is not None else None,
        run_id=str(run_id) if run_id is not None else None,
        stream=stream,
        contour=contour,
        sort=sort,
        group=group,
        count=len(items),
        groups=groups,
        items=items,
    )


@router.get("/api/trends/now", response_model=TrendListResponse)
def trends_now(
    db: DbDep,
    settings: SettingsDep,
    limit: LimitQuery = None,
    contour: ContourQuery = "all",
    sort: SortQuery = "rank",
    group: GroupQuery = "none",
) -> TrendListResponse:
    items = repository.load_trend_books(
        db, repository.NOW_STREAMS, _resolve_limit(limit, settings), contour=contour
    )
    return _envelope(db, "now", items, contour, sort, group)


@router.get("/api/trends/rising", response_model=TrendListResponse)
def trends_rising(
    db: DbDep,
    settings: SettingsDep,
    limit: LimitQuery = None,
    contour: ContourQuery = "all",
    sort: SortQuery = "rank",
    group: GroupQuery = "none",
) -> TrendListResponse:
    items = repository.load_trend_books(
        db, (STREAM_EARLY,), _resolve_limit(limit, settings), contour=contour
    )
    return _envelope(db, STREAM_EARLY, items, contour, sort, group)
