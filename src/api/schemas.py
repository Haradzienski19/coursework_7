"""Схемы ответов REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(description="Состояние сервиса")
    cache_available: bool = Field(description="Доступен ли локальный кэш источников")
    snapshot_available: bool = Field(description="Доступен ли снимок аналитической базы")
    schema_version: int = Field(description="Версия схемы витрины")
    as_of: int | None = Field(default=None, description="Дата среза последнего прогона")


class VersionResponse(BaseModel):
    name: str = Field(description="Название системы")
    version: str = Field(description="Версия приложения")
    stage: int = Field(description="Текущий этап roadmap")


class OpinionSummary(BaseModel):
    reviews_total: int = 0
    positive_share: float = 0.0
    neutral_share: float = 0.0
    negative_share: float = 0.0
    theme_summary: str | None = None
    sentiment_source: str | None = None
    coverage_note: str | None = None
    sources: list[str] = Field(
        default_factory=list, description="Источники отзывов, реально давшие тексты"
    )


class TrendBook(BaseModel):
    book_id: str
    title: str
    author: str | None = None
    stream: str
    rank: int | None = None
    score: float
    z_score_30: float | None = None
    accel_7_30: float | None = None
    views_30: int | None = None
    views_365: int | None = None
    ru_views_30: int | None = None
    world_views_30: int | None = None
    ru_share_30: float | None = None
    world_share_30: float | None = None
    first_published_year: int | None = None
    age_category: str | None = None
    origin: str | None = Field(
        default=None, description="Происхождение книги: RU-произведение/перевод/мир"
    )
    origin_label: str | None = Field(
        default=None, description="Человекочитаемая подпись происхождения"
    )
    flags: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    has_explain: bool = False
    opinion: OpinionSummary | None = None
    relevance: dict[str, Any] | None = Field(
        default=None, description="Объяснимая оценка: балл, полоса и вклад компонент"
    )
    systematization: dict[str, Any] | None = Field(
        default=None, description="Измерения группировки: полоса, контур, полнота, источник"
    )


class TrendGroupSummary(BaseModel):
    dimension: str
    key: str
    label: str
    count: int


class TrendListResponse(BaseModel):
    as_of: int | None = None
    run_id: str | None = None
    stream: str
    contour: str = "all"
    sort: str = "rank"
    group: str = "none"
    count: int
    groups: list[TrendGroupSummary] = Field(default_factory=list)
    items: list[TrendBook]


class DirectionSummary(BaseModel):
    direction_id: str
    macro_region: str | None = None
    genre: str | None = None
    form: str | None = None
    tag: str | None = None
    score: float
    trend_books: int
    books_total: int = 0
    ru_books: int = 0
    world_books: int = 0
    rank: int | None = None
    avg_z: float | None = None
    ru_views: int | None = None
    world_views: int | None = None
    top_book_ids: list[str] = Field(default_factory=list)


class DirectionListResponse(BaseModel):
    as_of: int | None = None
    count: int
    items: list[DirectionSummary]


class DirectionBook(BaseModel):
    book_id: str
    title: str
    first_published_year: int | None = None
    views_count: float = 0.0
    mentions_count: float | None = None
    z_score_30: float | None = None
    accel_7_30: float | None = None
    share: float = 0.0
    in_trend: bool = False
    quality_status: str = "ok"


class DirectionDetailResponse(BaseModel):
    direction: DirectionSummary
    books: list[DirectionBook]


class RollupRow(BaseModel):
    level: str
    macro_region: str | None = None
    genre: str | None = None
    book_id: str | None = None
    title: str | None = None
    views_count: float = 0.0
    books: int = 0


class RollupResponse(BaseModel):
    levels: list[str]
    count: int
    items: list[RollupRow]


class CubeRow(BaseModel):
    book_id: str
    title: str
    first_published_year: int | None = None
    macro_region: str | None = None
    genre: str | None = None
    form: str | None = None
    views_count: float = 0.0
    mentions_count: float | None = None
    z_score_30: float | None = None
    accel_7_30: float | None = None


class DiceResponse(BaseModel):
    groups: list[dict[str, Any]] | None = None
    count: int
    items: list[CubeRow]


class SliceRow(BaseModel):
    book_id: str
    title: str
    age_category: str | None = None
    views_count: float = 0.0
    mentions_count: float | None = None
    z_score_30: float | None = None
    accel_7_30: float | None = None
    points: int = 0


class SliceResponse(BaseModel):
    contour: str
    count: int
    items: list[SliceRow]


class SeriesPoint(BaseModel):
    date_id: int
    views_count: float = 0.0
    mentions_count: float | None = None
    z_score_30: float | None = None
    accel_7_30: float | None = None


class SeriesResponse(BaseModel):
    book_id: str
    title: str | None = None
    unit: str = Field(default="просмотры за день", description="Единица измерения точек ряда")
    metric: str = Field(default="views", description="Показатель ряда: views или mentions")
    contour: str = Field(default="RU + мир", description="Контур источников ряда")
    date_from: int | None = Field(default=None, description="Первая дата ряда YYYYMMDD")
    date_to: int | None = Field(default=None, description="Последняя дата ряда YYYYMMDD")
    sources: list[str] = Field(default_factory=list, description="Источники, давшие точки ряда")
    points: list[SeriesPoint]


class NobelEntry(BaseModel):
    book_id: str
    title: str
    author: str | None = None
    first_published_year: int | None = None
    data_status: str = "complete"
    award_year: int | None = None
    award_motivation: str | None = None
    stream: str | None = None
    z_score_30: float | None = None
    accel_7_30: float | None = None
    views_30: int | None = None
    wikipedia_url: str | None = None
    has_explain: bool = False
    opinion: OpinionSummary | None = None


class NobelResponse(BaseModel):
    official_reference: str
    note: str
    count: int
    include_incomplete: bool = False
    items: list[NobelEntry]


class SearchHit(BaseModel):
    book_id: str
    title: str
    original_title: str | None = None
    author: str | None = None
    language: str | None = None
    first_published_year: int | None = None
    quality_status: str = "ok"
    origin: str | None = Field(
        default=None, description="Происхождение книги: RU-произведение/перевод/мир"
    )
    origin_label: str | None = Field(
        default=None, description="Человекочитаемая подпись происхождения"
    )
    z_score_30: float | None = None
    accel_7_30: float | None = None
    views_30: int | None = None
    has_explain: bool = False
    opinion: OpinionSummary | None = None
    relevance: dict[str, Any] | None = Field(
        default=None, description="Объяснимая оценка релевантности под запрос"
    )
    systematization: dict[str, Any] | None = Field(
        default=None, description="Измерения группировки результата поиска"
    )


class SearchResponse(BaseModel):
    query: str
    mode: str
    sort: str = "rank"
    group: str = "none"
    count: int
    groups: list[TrendGroupSummary] = Field(default_factory=list)
    items: list[SearchHit]


class LiveSearchRequest(BaseModel):
    title: str = Field(min_length=2, description="Название книги для живого поиска")
    author: str | None = Field(default=None, description="Автор (уточняет запрос)")
    max_reviews: int | None = Field(default=None, ge=1, le=120)


class LiveSourceResult(BaseModel):
    site: str
    url: str | None = None
    review_count: int = 0
    positive_share: float = 0.0
    neutral_share: float = 0.0
    negative_share: float = 0.0
    theme_summary: str | None = None
    degraded: bool = False


class LiveSearchResponse(BaseModel):
    query: str
    mode: str
    sources: list[LiveSourceResult]
    overall: OpinionSummary | None = None
    themes_positive: list[dict[str, Any]] = Field(default_factory=list)
    themes_negative: list[dict[str, Any]] = Field(default_factory=list)
    degraded: list[str] = Field(default_factory=list)
    note: str | None = None


class ExplainResponse(BaseModel):
    run_id: str | None = None
    book_id: str
    title: str
    as_of: int | None = None
    stream: str | None = None
    trigger_count: int = 0
    claims_total: int = 0
    claims_verified: int = 0
    llm_used: bool = False
    coverage_note: str | None = None
    card: dict[str, Any] | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)
    contrast: dict[str, Any] | None = None


class ModelMetric(BaseModel):
    accuracy: float | None = None
    f1_macro: float | None = None
    f1_weighted: float | None = None


class ModelsComparisonResponse(BaseModel):
    available: bool
    dataset: str | None = None
    dataset_sha256: str | None = None
    created_at: str | None = None
    splits: dict[str, Any] | None = None
    models: dict[str, Any] = Field(default_factory=dict)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    unavailable: list[dict[str, Any]] = Field(default_factory=list)
    environment: dict[str, Any] | None = None
    note: str | None = None


class SourceStatusResponse(BaseModel):
    run_id: str
    source_id: str
    status: str
    requests: int = 0
    errors: int = 0
    message: str | None = None


class RunInfoResponse(BaseModel):
    run_id: str
    as_of: int | None = None
    status: str | None = None


class MetaResponse(BaseModel):
    db_path: str
    as_of: int | None = None
    counts: dict[str, int] = Field(default_factory=dict)
    trends: RunInfoResponse | None = None
    opinions: RunInfoResponse | None = None
    explanations: RunInfoResponse | None = None
    sources: list[SourceStatusResponse] = Field(default_factory=list)
    snapshot: dict[str, Any] | None = None
    live_enabled: bool = False


class ClusterBook(BaseModel):
    book_id: str
    title: str
    views_30: int = 0
    ru_share_30: float = 0.0
    in_trend: bool = False


class ClusterGroup(BaseModel):
    cluster_id: str
    label: str | None = None
    top_terms: list[str] = Field(default_factory=list)
    size: int = 0
    trend_books: int = 0
    views: int = 0
    ru_views: int = 0
    world_views: int = 0
    books: list[ClusterBook] = Field(default_factory=list)


class ClusterListResponse(BaseModel):
    run_id: str | None = None
    as_of: int | None = None
    contour: str = "all"
    count: int
    clusters: list[ClusterGroup] = Field(default_factory=list)
