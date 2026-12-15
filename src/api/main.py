"""FastAPI-приложение «ЛитТренд»."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src import config as project_config
from src.api.config import ApiSettings
from src.api.deps import SettingsDep
from src.api.routes_clusters import router as clusters_router
from src.api.routes_directions import router as directions_router
from src.api.routes_explain import router as explain_router
from src.api.routes_meta import router as meta_router
from src.api.routes_models import router as models_router
from src.api.routes_nobel import router as nobel_router
from src.api.routes_olap import router as olap_router
from src.api.routes_search import router as search_router
from src.api.routes_trends import router as trends_router
from src.api.schemas import HealthResponse, VersionResponse
from src.olap.db import OlapDatabase

LOGGER = logging.getLogger(__name__)

app = FastAPI(title=project_config.APP_NAME, version=project_config.APP_VERSION)

project_config.ensure_directories()
_static_dir = project_config.FRONTEND_DIR / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=_static_dir), name="static")

for _router in (
    meta_router,
    trends_router,
    clusters_router,
    directions_router,
    olap_router,
    nobel_router,
    search_router,
    explain_router,
    models_router,
):
    app.include_router(_router)


def _snapshot_state(settings: ApiSettings) -> tuple[bool, int | None]:
    if not settings.db_path.exists():
        return False, None
    try:
        with OlapDatabase(settings.db_path, read_only=True) as db:
            value = db.scalar("SELECT MAX(as_of) FROM mart_book_trend")
            as_of = int(value) if value is not None else None
        return True, as_of
    except Exception as error:  # noqa: BLE001 - health не должен падать из-за снимка
        LOGGER.warning("Снимок недоступен для health: %s", error)
        return False, None


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health(settings: SettingsDep) -> HealthResponse:
    snapshot_available, as_of = _snapshot_state(settings)
    return HealthResponse(
        status="ok",
        cache_available=project_config.CACHE_DB_PATH.exists(),
        snapshot_available=snapshot_available,
        schema_version=project_config.SCHEMA_VERSION,
        as_of=as_of,
    )


@app.get("/api/version", response_model=VersionResponse, tags=["service"])
def version() -> VersionResponse:
    return VersionResponse(
        name=project_config.APP_NAME,
        version=project_config.APP_VERSION,
        stage=project_config.STAGE,
    )


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(project_config.FRONTEND_DIR / "index.html")
