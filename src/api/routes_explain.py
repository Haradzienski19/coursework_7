"""Эндпоинт карточки «Почему» с контрастными словами и источниками."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api import repository
from src.api.deps import DbDep
from src.api.schemas import ExplainResponse

router = APIRouter(tags=["explain"])


@router.get("/api/explain/{book_id}", response_model=ExplainResponse)
def read_explain(book_id: str, db: DbDep) -> ExplainResponse:
    card = repository.load_card(db, book_id)
    if card is None:
        raise HTTPException(status_code=404, detail="Карточка «Почему» не найдена")
    return ExplainResponse(**card)
