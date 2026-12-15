"""Агрегация мнений читателей: тональность, темы и NMF поверх отзывов.

Модуль не знает названий книг: он принимает уже собранные отзывы и возвращает
детерминированный агрегат для витрины ``mart_book_opinion``.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.config import OPINION_MIN_REVIEWS, OPINION_N_TOPICS
from src.nlp.sentiment import SentimentClassifier, polarity_counts, polarity_shares
from src.nlp.text_clean import cyrillic_share, normalize_whitespace
from src.nlp.themes import build_theme_list, count_themes, summary_from_themes
from src.nlp.topics import Topic, run_topic_modeling
from src.nlp.wordclouds import STOP_WORDS

LOGGER = logging.getLogger(__name__)

LANGUAGE_THRESHOLD = 0.5
_TOPIC_STOP_WORDS: tuple[str, ...] = tuple(sorted(STOP_WORDS))


def review_text_hash(text: str) -> str:
    """Стабильный хэш нормализованного текста отзыва для дедупликации."""
    normalized = normalize_whitespace(text)
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class ReviewItem:
    """Один отзыв с провенансом источника."""

    source_id: str
    source_url: str
    text: str

    @property
    def language(self) -> str:
        return "ru" if cyrillic_share(self.text) >= LANGUAGE_THRESHOLD else "en"

    @property
    def text_hash(self) -> str:
        return review_text_hash(self.text)


@dataclass(frozen=True, slots=True)
class BookOpinion:
    """Агрегат мнений по одной книге."""

    book_id: str
    stream: str | None
    reviews_total: int
    counts: dict[str, int]
    shares: dict[str, int]
    sentiment_source: str
    themes_positive: list[dict[str, Any]]
    themes_negative: list[dict[str, Any]]
    topics: list[Topic]
    theme_summary: str
    sources: tuple[str, ...]
    coverage_note: str | None

    def topics_as_dict(self) -> list[dict[str, Any]]:
        return [
            {"topic_id": topic.topic_id, "keywords": list(topic.keywords)} for topic in self.topics
        ]

    def as_dict(self) -> dict[str, Any]:
        return {
            "book_id": self.book_id,
            "stream": self.stream,
            "reviews_total": self.reviews_total,
            "counts": self.counts,
            "shares": self.shares,
            "sentiment_source": self.sentiment_source,
            "themes_positive": self.themes_positive,
            "themes_negative": self.themes_negative,
            "topics": self.topics_as_dict(),
            "theme_summary": self.theme_summary,
            "sources": list(self.sources),
            "coverage_note": self.coverage_note,
        }


def _empty_opinion(
    book_id: str,
    stream: str | None,
    sentiment_source: str,
    coverage_note: str,
) -> BookOpinion:
    return BookOpinion(
        book_id=book_id,
        stream=stream,
        reviews_total=0,
        counts={"positive": 0, "neutral": 0, "negative": 0},
        shares={"positive": 0, "neutral": 0, "negative": 0},
        sentiment_source=sentiment_source,
        themes_positive=[],
        themes_negative=[],
        topics=[],
        theme_summary="Отзывов не найдено, мнения читателей недоступны.",
        sources=(),
        coverage_note=coverage_note,
    )


def analyze_reviews(
    book_id: str,
    stream: str | None,
    reviews: Sequence[ReviewItem],
    classifier: SentimentClassifier,
    n_topics: int = OPINION_N_TOPICS,
    min_reviews: int = OPINION_MIN_REVIEWS,
) -> BookOpinion:
    """Считает тональность, темы и NMF по списку отзывов одной книги."""
    texts = [review.text for review in reviews if review.text]
    if not texts:
        return _empty_opinion(
            book_id,
            stream,
            classifier.last_source,
            "отзывы не найдены ни в одном источнике",
        )

    polarities = classifier.classify(texts)
    counts = polarity_counts(polarities)
    shares = polarity_shares(counts)
    grouped = count_themes(texts, polarities)
    themes_positive = build_theme_list(grouped["positive"])
    themes_negative = build_theme_list(grouped["negative"])
    topic_result = run_topic_modeling(texts, n_topics=n_topics, stop_words=_TOPIC_STOP_WORDS)
    summary = summary_from_themes(themes_positive, themes_negative, shares)

    coverage_note: str | None = None
    if len(texts) < min_reviews:
        coverage_note = f"мало отзывов: {len(texts)} < {min_reviews}"

    sources: list[str] = []
    for review in reviews:
        if review.source_id not in sources:
            sources.append(review.source_id)

    return BookOpinion(
        book_id=book_id,
        stream=stream,
        reviews_total=len(texts),
        counts=counts,
        shares=shares,
        sentiment_source=classifier.last_source,
        themes_positive=themes_positive,
        themes_negative=themes_negative,
        topics=topic_result.topics,
        theme_summary=summary,
        sources=tuple(sources),
        coverage_note=coverage_note,
    )
