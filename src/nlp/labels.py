"""Единая схема меток: рейтинги 1..5 и классы моделей 0..4."""

from __future__ import annotations

import re
from collections.abc import Iterable

RATINGS: tuple[int, ...] = (1, 2, 3, 4, 5)
RATING_TO_INDEX: dict[int, int] = {rating: rating - 1 for rating in RATINGS}
INDEX_TO_RATING: dict[int, int] = {index: index + 1 for index in range(len(RATINGS))}
RATING_TO_POLARITY: dict[int, str] = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive",
}
POLARITY_TO_SCORE: dict[str, int] = {"negative": -1, "neutral": 0, "positive": 1}
POLARITIES: tuple[str, ...] = ("negative", "neutral", "positive")
CLASS_LABELS: tuple[str, ...] = tuple(str(rating) for rating in RATINGS)

_STAR_PATTERN = re.compile(r"(\d)\s*(?:star|stars|звезд)")
_INDEX_PATTERN = re.compile(r"(?:label|class)[_\s-]?(\d+)")


def encode_ratings(ratings: Iterable[float]) -> list[int]:
    """Переводит рейтинги 1..5 в индексы классов 0..4."""
    encoded: list[int] = []
    for value in ratings:
        rating = int(round(float(value)))
        if rating not in RATING_TO_INDEX:
            raise ValueError(f"Недопустимый рейтинг: {value!r}")
        encoded.append(RATING_TO_INDEX[rating])
    return encoded


def decode_indices(indices: Iterable[int]) -> list[int]:
    """Переводит индексы классов 0..4 в рейтинги 1..5."""
    decoded: list[int] = []
    for value in indices:
        index = int(value)
        if index not in INDEX_TO_RATING:
            raise ValueError(f"Недопустимый индекс класса: {value!r}")
        decoded.append(INDEX_TO_RATING[index])
    return decoded


def rating_to_polarity(rating: int) -> str:
    """Возвращает тональность для рейтинга 1..5."""
    try:
        return RATING_TO_POLARITY[int(rating)]
    except KeyError as error:
        raise ValueError(f"Недопустимый рейтинг: {rating!r}") from error


def index_to_polarity(index: int) -> str:
    """Возвращает тональность для индекса класса 0..4."""
    return rating_to_polarity(INDEX_TO_RATING[int(index)])


def class_labels() -> list[str]:
    """Подписи классов в порядке индексов: 1..5."""
    return list(CLASS_LABELS)


def _polarity_from_score(score: float | None) -> str:
    if score is None:
        return "neutral"
    if score >= 0.65:
        return "positive"
    if score <= 0.35:
        return "negative"
    return "neutral"


def normalize_sentiment_label(label: str, score: float | None = None) -> str:
    """Сводит метку классификатора к negative/neutral/positive."""
    normalized = (label or "").strip().lower()
    if not normalized:
        return _polarity_from_score(score)

    for polarity in POLARITIES:
        if polarity in normalized:
            return polarity

    star_match = _STAR_PATTERN.search(normalized)
    if star_match:
        stars = int(star_match.group(1))
        if stars in RATING_TO_POLARITY:
            return RATING_TO_POLARITY[stars]

    index_match = _INDEX_PATTERN.search(normalized)
    if index_match:
        index = int(index_match.group(1))
        if index in INDEX_TO_RATING:
            return index_to_polarity(index)

    return _polarity_from_score(score)
