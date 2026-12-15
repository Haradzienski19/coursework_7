"""Эндпоинт вкладки «Нобелевский кейс»."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from src.api import repository
from src.api.deps import DbDep, SettingsDep
from src.api.schemas import NobelResponse

router = APIRouter(tags=["nobel"])

OFFICIAL_URL = "https://www.nobelprize.org/prizes/literature/"
OFFICIAL_NOTE = (
    "Официальная формулировка Нобелевского комитета не перефразируется: текст решения "
    "приводится по ссылке NobelPrize.org, а карточка сопоставляет её с живой реакцией "
    "читателей (тональность, темы и контрастные слова из витрин мнений и карточек)."
)


@router.get("/api/nobel", response_model=NobelResponse)
def read_nobel(
    db: DbDep,
    settings: SettingsDep,
    limit: Annotated[int | None, Query(ge=1, le=500)] = None,
    include_incomplete: Annotated[
        bool, Query(description="Показывать записи без автора или года публикации")
    ] = False,
) -> NobelResponse:
    resolved = limit if limit is not None else settings.default_limit
    items = repository.load_nobel_books(db, resolved, include_incomplete=include_incomplete)
    return NobelResponse(
        official_reference=OFFICIAL_URL,
        note=OFFICIAL_NOTE,
        count=len(items),
        include_incomplete=include_incomplete,
        items=items,
    )
