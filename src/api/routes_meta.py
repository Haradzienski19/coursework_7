"""Эндпоинт паспорта снимка и состояния витрин."""

from __future__ import annotations

from fastapi import APIRouter

from src.api import repository
from src.api.deps import DbDep, SettingsDep
from src.api.schemas import MetaResponse

router = APIRouter(tags=["meta"])


@router.get("/api/meta", response_model=MetaResponse)
def read_meta(db: DbDep, settings: SettingsDep) -> MetaResponse:
    data = repository.load_meta(db, str(settings.db_path), settings.enable_live)
    return MetaResponse(**data)
