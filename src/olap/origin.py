"""Происхождение книги: русскоязычное произведение, RU-источник, перевод, мировая.

Контур просмотров (``contour``) отвечает на вопрос «где читают» — по долям
русскоязычных и мировых просмотров. Происхождение (``origin``) отвечает на
другой вопрос «что это за книга»: написана ли она на русском, найдена ли через
русскоязычный каталог или это перевод/мировая литература. Две оси не совпадают
и намеренно разведены в API и витрине.
"""

from __future__ import annotations

ORIGIN_RU_WORK = "ru_work"
ORIGIN_RU_SOURCE = "ru_source"
ORIGIN_TRANSLATED = "translated"
ORIGIN_WORLD = "world_work"

ORIGIN_LABELS: dict[str, str] = {
    ORIGIN_RU_WORK: "русскоязычное произведение",
    ORIGIN_RU_SOURCE: "RU-источник",
    ORIGIN_TRANSLATED: "перевод / охват RU",
    ORIGIN_WORLD: "мировая литература",
}

# Источники-каталоги русскоязычных списков книг.
RU_LIST_SOURCE_IDS: frozenset[str] = frozenset({"fantlab", "labirint", "livelib"})

_RU_LANGUAGE_MARKERS: tuple[str, ...] = ("русск",)


def is_russian_language(original_language: str | None) -> bool:
    """Считает произведение русскоязычным по языку оригинала из Wikidata."""
    text = (original_language or "").strip().lower()
    return any(marker in text for marker in _RU_LANGUAGE_MARKERS)


def origin_label(origin: str | None) -> str:
    return ORIGIN_LABELS.get(origin or "", ORIGIN_LABELS[ORIGIN_WORLD])


def classify_origin(
    original_language: str | None = None,
    has_ru_translation: bool = False,
    discovery_source: str | None = None,
) -> str:
    """Относит книгу к одной из четырёх групп происхождения.

    Приоритет: русскоязычное произведение важнее источника обнаружения, а
    источник-каталог важнее простого наличия русскоязычной статьи о переводе.
    """
    if is_russian_language(original_language):
        return ORIGIN_RU_WORK
    if (discovery_source or "") in RU_LIST_SOURCE_IDS:
        return ORIGIN_RU_SOURCE
    if has_ru_translation:
        return ORIGIN_TRANSLATED
    return ORIGIN_WORLD
