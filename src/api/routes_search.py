"""Вторичный поиск по названию: офлайн по снимку и точечный живой режим."""

from __future__ import annotations

import asyncio
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from src.api import repository
from src.api.config import ApiSettings
from src.api.deps import DbDep, SettingsDep
from src.api.live import run_live_search
from src.api.schemas import (
    LiveSearchRequest,
    LiveSearchResponse,
    SearchResponse,
)
from src.collectors.base import HttpClient
from src.trends import STREAM_LABELS, relevance

router = APIRouter(tags=["search"])

SearchSortQuery = Annotated[str, Query(pattern="^(rank|relevance)$")]
SearchGroupQuery = Annotated[str, Query(pattern="^(none|relevance|origin|completeness|source)$")]


@router.get("/api/search", response_model=SearchResponse)
def search_offline(
    db: DbDep,
    settings: SettingsDep,
    q: Annotated[str, Query(min_length=2, description="Название книги из снимка")],
    limit: Annotated[int | None, Query(ge=1, le=200)] = None,
    include_service: bool = False,
    sort: SearchSortQuery = "rank",
    group: SearchGroupQuery = "none",
) -> SearchResponse:
    resolved = limit if limit is not None else settings.default_limit
    items = repository.search_books(db, q, resolved, include_service=include_service, sort=sort)
    groups = relevance.build_groups(items, group, STREAM_LABELS) if group != "none" else []
    return SearchResponse(
        query=q,
        mode="offline",
        sort=sort,
        group=group,
        count=len(items),
        groups=groups,
        items=items,
    )


@router.post("/api/search/live", response_model=LiveSearchResponse)
async def search_live(
    payload: LiveSearchRequest,
    settings: SettingsDep,
) -> LiveSearchResponse:
    if not settings.enable_live:
        raise HTTPException(status_code=403, detail="Живой режим отключён")
    max_reviews = payload.max_reviews or settings.live_max_reviews
    call_settings = ApiSettings(
        db_path=settings.db_path,
        enable_live=settings.enable_live,
        default_limit=settings.default_limit,
        live_max_reviews=max_reviews,
        live_timeout_seconds=settings.live_timeout_seconds,
    )
    try:
        async with HttpClient(timeout=settings.live_timeout_seconds) as client:
            result = await asyncio.wait_for(
                run_live_search(client, payload.title, payload.author, call_settings),
                timeout=settings.live_timeout_seconds + 10,
            )
    except TimeoutError as error:
        raise HTTPException(
            status_code=504, detail="Живой запрос превысил лимит времени"
        ) from error
    return LiveSearchResponse(**result)
