"""Aspect-based анализ тональности с корректной шкалой рейтингов 1..5."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.nlp.labels import decode_indices

ASPECT_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Plot": (
        "plot",
        "story",
        "ending",
        "twist",
        "pacing",
        "narrative",
        "arc",
        "сюжет",
        "концов",
        "финал",
    ),
    "Characters": (
        "character",
        "protagonist",
        "dialogue",
        "hero",
        "villain",
        "персонаж",
        "герой",
        "герои",
    ),
    "Style": (
        "writing",
        "prose",
        "style",
        "language",
        "description",
        "poetic",
        "стиль",
        "слог",
        "язык",
    ),
    "World": (
        "world",
        "setting",
        "magic",
        "system",
        "lore",
        "atmosphere",
        "мир",
        "сеттинг",
        "атмосфер",
    ),
}


@dataclass(frozen=True, slots=True)
class AspectSummary:
    aspect: str
    average_rating: float | None
    reviews: int


def summarize_aspects(
    texts: Sequence[str],
    predicted_indices: Sequence[int],
    sample_limit: int = 300,
) -> dict[str, AspectSummary]:
    """Считает средний рейтинг 1..5 по аспектам отзывов."""
    if len(texts) != len(predicted_indices):
        raise ValueError("Количество текстов и предсказаний не совпадает")

    ratings = decode_indices(predicted_indices)
    limit = min(sample_limit, len(texts))
    buckets: dict[str, list[int]] = {aspect: [] for aspect in ASPECT_KEYWORDS}

    for position in range(limit):
        lowered = texts[position].lower()
        rating = ratings[position]
        for aspect, keywords in ASPECT_KEYWORDS.items():
            if any(keyword in lowered for keyword in keywords):
                buckets[aspect].append(rating)

    summaries: dict[str, AspectSummary] = {}
    for aspect, values in buckets.items():
        summaries[aspect] = AspectSummary(
            aspect=aspect,
            average_rating=round(sum(values) / len(values), 3) if values else None,
            reviews=len(values),
        )
    return summaries
