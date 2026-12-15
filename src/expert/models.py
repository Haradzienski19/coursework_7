"""Модели экспертного слоя: книга, тренд, мнения, направления и отзывы."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.trends.features import BookFeatures
from src.utils.urls import normalize_url


@dataclass(frozen=True, slots=True)
class BookProfile:
    """Метаданные книги, необходимые для фактов и карточки."""

    book_id: str
    title: str
    author_id: str | None
    author_name: str | None
    first_published_year: int | None
    inception_year: int | None
    year_basis: str
    age_category: str
    original_language: str | None
    has_ru_translation: bool
    discovery_source: str
    wikidata_id: str | None
    wikipedia_url_ru: str | None
    wikipedia_url_en: str | None
    awards: tuple[str, ...] = ()

    def best_url(self) -> str | None:
        if self.wikidata_id:
            return normalize_url(f"https://www.wikidata.org/wiki/{self.wikidata_id}")
        return normalize_url(self.wikipedia_url_ru) or normalize_url(self.wikipedia_url_en)


@dataclass(frozen=True, slots=True)
class TrendInfo:
    """Строка витрины трендов для книги."""

    run_id: str
    as_of: int
    stream: str
    score: float
    rank: int | None
    z_score_30: float
    accel_7_30: float
    views_30: int
    views_365: int
    ru_share_30: float
    world_share_30: float
    flags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OpinionInfo:
    """Агрегат мнений читателей по книге."""

    run_id: str
    as_of: int
    reviews_total: int
    positive: int
    neutral: int
    negative: int
    positive_share: float
    neutral_share: float
    negative_share: float
    sentiment_source: str
    themes_positive: tuple[dict[str, Any], ...]
    themes_negative: tuple[dict[str, Any], ...]
    topics: tuple[dict[str, Any], ...]
    theme_summary: str
    sources: tuple[str, ...]
    coverage_note: str | None


@dataclass(frozen=True, slots=True)
class DirectionInfo:
    """Трендовое направление, к которому относится книга."""

    direction_id: str
    macro_region: str | None
    genre: str | None
    form: str | None
    rank: int | None
    score: float
    trend_books: int

    def label(self) -> str:
        parts = [part for part in (self.genre, self.macro_region, self.form) if part]
        return " / ".join(parts) if parts else self.direction_id


@dataclass(frozen=True, slots=True)
class ReviewSample:
    """Один сохранённый отзыв с провенансом."""

    source_id: str
    source_url: str
    text: str
    text_hash: str
    language: str | None = None


@dataclass(frozen=True, slots=True)
class AdaptationInfo:
    """Экранизация произведения по данным Wikidata."""

    book_id: str
    film_qid: str
    film_label: str
    year: int | None = None


@dataclass(frozen=True, slots=True)
class BookContext:
    """Все входные данные для фактов и карточки одной книги."""

    profile: BookProfile
    features: BookFeatures | None
    trend: TrendInfo | None
    opinion: OpinionInfo | None
    directions: tuple[DirectionInfo, ...]
    reviews: tuple[ReviewSample, ...]
    polarities: tuple[str, ...] = ()
