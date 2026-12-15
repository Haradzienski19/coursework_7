"""Тематическая таксономия отзывов и русские подписи."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

THEME_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Plot / Story": (
        "plot",
        "story",
        "narrative",
        "сюжет",
        "история",
        "повествование",
        "линия",
        "развитие",
    ),
    "Characters": (
        "character",
        "characters",
        "hero",
        "heroes",
        "персонаж",
        "персонажи",
        "герой",
        "герои",
        "образ",
    ),
    "Writing / Style": (
        "writing",
        "style",
        "prose",
        "language",
        "написан",
        "язык",
        "стиль",
        "слог",
        "перевод",
        "редактур",
    ),
    "Pacing": (
        "pacing",
        "темп",
        "динамик",
        "затянут",
        "ритм",
    ),
    "Atmosphere": (
        "atmosphere",
        "mood",
        "атмосфер",
        "настроен",
        "мрач",
        "уют",
        "эмоци",
    ),
    "Ending": (
        "ending",
        "finale",
        "концов",
        "финал",
        "развязк",
        "эпилог",
    ),
    "Worldbuilding": (
        "worldbuilding",
        "setting",
        "мир",
        "сеттинг",
        "вселен",
        "лора",
    ),
    "Emotion": (
        "emotional",
        "touching",
        "чувств",
        "эмоц",
        "трог",
        "душев",
    ),
    "Originality": (
        "original",
        "fresh",
        "unique",
        "оригин",
        "необыч",
        "свеж",
        "новиз",
    ),
    "Romance / Relationships": (
        "romance",
        "relationship",
        "роман",
        "любов",
        "отношен",
    ),
    "Action / Suspense": (
        "suspense",
        "thriller",
        "экшен",
        "напряж",
        "интриг",
        "триллер",
        "детектив",
        "саспенс",
    ),
    "Humor": ("humor", "funny", "юмор", "смешн", "ирони", "шутк"),
}

THEME_RU: dict[str, str] = {
    "Plot / Story": "Сюжет",
    "Characters": "Персонажи",
    "Writing / Style": "Стиль и язык",
    "Pacing": "Темп",
    "Atmosphere": "Атмосфера",
    "Ending": "Финал",
    "Worldbuilding": "Мир и сеттинг",
    "Emotion": "Эмоциональность",
    "Originality": "Оригинальность",
    "Romance / Relationships": "Романтика и отношения",
    "Action / Suspense": "Динамика и напряжение",
    "Humor": "Юмор",
}


def ru_theme(theme: str) -> str:
    """Возвращает русскую подпись темы."""
    return THEME_RU.get(theme, theme)


def count_themes(texts: Sequence[str], polarities: Sequence[str]) -> dict[str, Counter[str]]:
    """Считает упоминания тем отдельно для позитивных и негативных отзывов."""
    if len(texts) != len(polarities):
        raise ValueError("Количество текстов и меток тональности не совпадает")

    grouped: dict[str, Counter[str]] = {
        "positive": Counter(),
        "negative": Counter(),
    }
    for text, polarity in zip(texts, polarities, strict=True):
        if polarity not in grouped:
            continue
        lowered = text.lower()
        for theme, keywords in THEME_KEYWORDS.items():
            hits = sum(lowered.count(keyword) for keyword in keywords)
            if hits:
                grouped[polarity][theme] += hits
    return grouped


def build_theme_list(counter: Counter[str], max_items: int = 5) -> list[dict[str, object]]:
    """Преобразует счётчик тем в список с относительным весом."""
    total = sum(counter.values()) or 1
    return [
        {"theme": ru_theme(theme), "score": max(20, int(count / total * 100))}
        for theme, count in counter.most_common(max_items)
    ]


def theme_phrase(theme: str) -> str:
    """Фраза для блока «плюсы/минусы»."""
    return THEME_RU.get(theme, theme)


def summary_from_themes(
    positive: list[dict[str, object]],
    negative: list[dict[str, object]],
    sentiment: dict[str, int],
) -> str:
    """Короткий вывод по темам и распределению тональности.

    Формулировка без служебных слов и сырых словоформ («отзывы», «в целом»,
    «склоняются»): остаются только темы и понятные глаголы.
    """
    positive_count = sentiment.get("positive", 0)
    negative_count = sentiment.get("negative", 0)
    lead = (
        "Преобладают положительные оценки"
        if positive_count >= negative_count
        else "Критика заметнее похвалы"
    )
    parts = [lead]
    positive_names = [str(item["theme"]) for item in positive[:2]]
    negative_names = [str(item["theme"]) for item in negative[:2]]
    if positive_names:
        parts.append("хвалят: " + ", ".join(positive_names))
    if negative_names:
        parts.append("критикуют: " + ", ".join(negative_names))
    return " · ".join(parts) + "."
