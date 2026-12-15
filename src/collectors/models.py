"""Общие структуры данных коллекторов."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class PageviewPoint:
    """Одна точка дневного ряда просмотров."""

    date_id: int
    views: int


@dataclass(frozen=True, slots=True)
class TopArticle:
    """Статья из топа Wikimedia за день."""

    project: str
    title: str
    views: int
    rank: int


@dataclass(frozen=True, slots=True)
class Candidate:
    """Книга-кандидат, найденная источником (без ручного списка)."""

    book_id: str
    title: str
    discovery_source: str
    author_name: str | None = None
    wikidata_id: str | None = None
    openlibrary_id: str | None = None
    year: int | None = None
    detail: str | None = None
    score: float | None = None


@dataclass(slots=True)
class BookMetadata:
    """Нормализованные метаданные книги для измерений."""

    book_id: str
    title: str
    discovery_source: str
    author_id: str | None = None
    author_name: str | None = None
    author_country: str | None = None
    original_language: str | None = None
    first_published_year: int | None = None
    inception_year: int | None = None
    year_basis: str | None = None
    wikidata_id: str | None = None
    openlibrary_id: str | None = None
    wikipedia_url_ru: str | None = None
    wikipedia_url_en: str | None = None
    genres: tuple[str, ...] = ()
    form: str = "проза"
    awards: tuple[str, ...] = ()
    sitelinks: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FeedItem:
    """Запись RSS-ленты или списка книг."""

    feed: str
    title: str
    link: str
    summary: str = ""
    published: str | None = None


@dataclass(slots=True)
class CollectorStats:
    """Счётчики и статус одного источника за запуск."""

    source_id: str
    requests: int = 0
    errors: int = 0
    status: str = "ok"
    message: str | None = None

    def record_request(self) -> None:
        self.requests += 1

    def record_error(self, message: str) -> None:
        self.errors += 1
        self.status = "degraded"
        self.message = message

    def fail(self, message: str) -> None:
        self.status = "failed"
        self.message = message
        self.errors += 1
