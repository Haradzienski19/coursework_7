"""Эндпоинт кластеров книг для визуализации читательских ниш."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from src.api.deps import DbDep
from src.api.schemas import ClusterListResponse
from src.trends.clusters import load_clusters

router = APIRouter(tags=["clusters"])


@router.get("/api/clusters", response_model=ClusterListResponse)
def list_clusters(
    db: DbDep,
    contour: Annotated[str, Query(pattern="^(ru|world|all)$")] = "all",
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> ClusterListResponse:
    payload = load_clusters(db, contour=contour, limit=limit)
    return ClusterListResponse(contour=contour, **payload)
