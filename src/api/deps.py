"""Зависимости FastAPI: доступ к снимку и настройкам витрины."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, HTTPException

from src.api.config import ApiSettings
from src.olap.db import OlapDatabase

_settings: ApiSettings | None = None


def get_settings() -> ApiSettings:
    global _settings
    if _settings is None:
        _settings = ApiSettings.from_env()
    return _settings


def reset_settings() -> None:
    """Сбрасывает кэш настроек (нужно тестам)."""
    global _settings
    _settings = None


SettingsDep = Annotated[ApiSettings, Depends(get_settings)]


def get_db(settings: SettingsDep) -> Iterator[OlapDatabase]:
    if not settings.db_path.exists():
        raise HTTPException(status_code=503, detail="Снимок аналитической базы недоступен")
    db = OlapDatabase(settings.db_path, read_only=True)
    try:
        yield db
    finally:
        db.close()


DbDep = Annotated[OlapDatabase, Depends(get_db)]
