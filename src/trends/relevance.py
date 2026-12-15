"""Прозрачная оценка релевантности и систематизация книг витрины.

Оценка детерминирована и объяснима: итоговый балл 0..100 складывается из
фиксированного набора взвешенных компонент, у каждой компоненты сохраняется
сырое значение, нормировка и вклад. Это позволяет показать пользователю,
почему книга попала выше или ниже, а не только ранжировать «по score».
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.olap.origin import origin_label

COMPONENT_LABELS: dict[str, str] = {
    "trend_signal": "Сила тренда (Z_30)",
    "acceleration": "Ускорение (A_7/30)",
    "opinion_evidence": "Мнения читателей",
    "explainability": "Объяснимость (карточка и основания)",
    "completeness": "Полнота данных",
}

RELEVANCE_WEIGHTS: dict[str, float] = {
    "trend_signal": 0.30,
    "acceleration": 0.15,
    "opinion_evidence": 0.20,
    "explainability": 0.15,
    "completeness": 0.20,
}

BAND_THRESHOLDS: tuple[tuple[float, str], ...] = ((70.0, "high"), (45.0, "medium"))
BAND_LABELS: dict[str, str] = {"high": "высокая", "medium": "средняя", "low": "низкая"}

COMPLETENESS_LABELS: dict[str, str] = {
    "full": "полные данные",
    "partial": "частичные данные",
    "sparse": "минимум данных",
}

CONTOUR_LABELS: dict[str, str] = {
    "ru": "RU-контур (доля просмотров)",
    "world": "мировой контур (доля просмотров)",
    "mixed": "смешанный контур (доля просмотров)",
}

# Группировка по происхождению книги: русскоязычное произведение, RU-источник,
# перевод/охват RU, мировая литература. Это отдельная ось от контура просмотров.
GROUP_DIMENSIONS: tuple[str, ...] = (
    "relevance",
    "stream",
    "contour",
    "origin",
    "completeness",
    "source",
    "direction",
)

# Объяснимая оценка под поисковый запрос: текстовое совпадение доминирует,
# остальные сигналы (тренд, мнения, полнота метаданных) доступны не всегда.
SEARCH_COMPONENT_LABELS: dict[str, str] = {
    "text_match": "Совпадение с запросом",
    "trend_signal": "Сигнал тренда (Z_30/A)",
    "opinion_evidence": "Мнения читателей",
    "completeness": "Полнота метаданных",
}

SEARCH_WEIGHTS: dict[str, float] = {
    "text_match": 0.50,
    "trend_signal": 0.15,
    "opinion_evidence": 0.15,
    "completeness": 0.20,
}

_WORD_SPLIT = re.compile(r"[^\w]+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class RelevanceComponent:
    """Один вклад в итоговую оценку релевантности."""

    code: str
    label: str
    raw: float
    normalized: float
    weight: float
    contribution: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "label": self.label,
            "raw": round(self.raw, 4),
            "normalized": round(self.normalized, 4),
            "weight": self.weight,
            "contribution": round(self.contribution, 2),
        }


@dataclass(frozen=True, slots=True)
class RelevanceScore:
    """Итоговая объяснимая оценка с разбивкой по компонентам."""

    total: float
    band: str
    components: tuple[RelevanceComponent, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": round(self.total, 1),
            "band": self.band,
            "band_label": BAND_LABELS.get(self.band, self.band),
            "components": [component.to_dict() for component in self.components],
            "notes": list(self.notes),
        }


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _num(value: object) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


def _band(total: float) -> str:
    for threshold, name in BAND_THRESHOLDS:
        if total >= threshold:
            return name
    return "low"


def _opinion_component(book: Mapping[str, Any]) -> float:
    opinion = book.get("opinion")
    if not isinstance(opinion, Mapping):
        return 0.0
    reviews = _num(opinion.get("reviews_total"))
    if reviews <= 0:
        return 0.0
    volume = _clamp01(math.log1p(reviews) / math.log1p(50))
    positive = _num(opinion.get("positive_share"))
    negative = _num(opinion.get("negative_share"))
    clarity = _clamp01(max(positive, negative) / 100.0)
    return _clamp01(0.5 * volume + 0.5 * clarity)


def _explainability_component(book: Mapping[str, Any]) -> float:
    base = 0.6 if book.get("has_explain") else 0.0
    reasons = book.get("reasons")
    count = len(reasons) if isinstance(reasons, Sequence) and not isinstance(reasons, str) else 0
    return _clamp01(base + min(count, 3) / 3.0 * 0.4)


def _completeness_component(book: Mapping[str, Any]) -> float:
    checks = (
        bool(book.get("author")),
        book.get("first_published_year") is not None,
        bool(book.get("age_category")),
        book.get("views_30") is not None,
        isinstance(book.get("opinion"), Mapping),
        bool(book.get("has_explain")),
    )
    return sum(1 for present in checks if present) / len(checks)


def score_trend_relevance(book: Mapping[str, Any]) -> RelevanceScore:
    """Считает объяснимую оценку релевантности книги-тренда."""
    raw_values: dict[str, float] = {
        "trend_signal": _num(book.get("z_score_30")),
        "acceleration": _num(book.get("accel_7_30")),
    }
    normalized: dict[str, float] = {
        "trend_signal": _clamp01(raw_values["trend_signal"] / 4.0),
        "acceleration": _clamp01(raw_values["acceleration"] / 2.0),
        "opinion_evidence": _opinion_component(book),
        "explainability": _explainability_component(book),
        "completeness": _completeness_component(book),
    }
    raw_values["opinion_evidence"] = _num(
        (book.get("opinion") or {}).get("reviews_total")
        if isinstance(book.get("opinion"), Mapping)
        else 0
    )
    raw_values["explainability"] = 1.0 if book.get("has_explain") else 0.0
    raw_values["completeness"] = round(normalized["completeness"] * 100.0, 1)

    components = tuple(
        RelevanceComponent(
            code=code,
            label=COMPONENT_LABELS[code],
            raw=raw_values[code],
            normalized=normalized[code],
            weight=RELEVANCE_WEIGHTS[code],
            contribution=normalized[code] * RELEVANCE_WEIGHTS[code] * 100.0,
        )
        for code in COMPONENT_LABELS
    )
    total = sum(component.contribution for component in components)

    notes: list[str] = []
    ranked = sorted(components, key=lambda item: item.contribution, reverse=True)
    for component in ranked[:2]:
        if component.contribution <= 0:
            continue
        notes.append(f"{component.label}: вклад {component.contribution:.0f} из 100")
    if normalized["completeness"] < 0.5:
        notes.append("Мало полей: часть сигналов недоступна, оценка занижена")

    return RelevanceScore(
        total=total,
        band=_band(total),
        components=components,
        notes=tuple(notes),
    )


def _completeness_group(normalized: float) -> str:
    if normalized >= 0.8:
        return "full"
    if normalized >= 0.5:
        return "partial"
    return "sparse"


def _contour_focus(book: Mapping[str, Any]) -> str:
    ru = _num(book.get("ru_share_30"))
    world = _num(book.get("world_share_30"))
    if ru >= 0.6 and ru > world:
        return "ru"
    if world >= 0.6 and world > ru:
        return "world"
    return "mixed"


def assign_systematization(book: Mapping[str, Any], score: RelevanceScore) -> dict[str, Any]:
    """Возвращает измерения систематизации: полоса, контур, полнота, источник, направление."""
    completeness = next(
        (
            component.normalized
            for component in score.components
            if component.code == "completeness"
        ),
        0.0,
    )
    completeness_group = _completeness_group(completeness)
    origin = str(book.get("origin") or "")
    source = book.get("discovery_source") or book.get("stream")
    return {
        "band": score.band,
        "band_label": BAND_LABELS.get(score.band, score.band),
        "contour": _contour_focus(book),
        "origin": origin or None,
        "origin_label": origin_label(origin) if origin else None,
        "completeness": completeness_group,
        "completeness_label": COMPLETENESS_LABELS[completeness_group],
        "stream": book.get("stream"),
        "source": source,
        "direction": book.get("direction"),
    }


def attach_relevance(book: Mapping[str, Any]) -> dict[str, Any]:
    """Возвращает копию книги с полями ``relevance`` и ``systematization``."""
    enriched = dict(book)
    score = score_trend_relevance(book)
    enriched["relevance"] = score.to_dict()
    enriched["systematization"] = assign_systematization(book, score)
    return enriched


def sort_by_relevance(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Стабильно сортирует книги по убыванию объяснимой оценки."""

    def key(item: Mapping[str, Any]) -> tuple[float, float]:
        relevance = item.get("relevance")
        total = _num(relevance.get("total")) if isinstance(relevance, Mapping) else 0.0
        return (-total, _num(item.get("rank")))

    return sorted(items, key=key)


def _tokenize(text: str) -> list[str]:
    return [token for token in _WORD_SPLIT.split(text.lower()) if token]


def _text_match_component(book: Mapping[str, Any], query: str) -> float:
    """Совпадение запроса с названием/оригиналом/автором: покрытие + точное вхождение."""
    query_tokens = _tokenize(query)
    if not query_tokens:
        return 0.0
    haystack = " ".join(
        str(book.get(field) or "") for field in ("title", "original_title", "author")
    )
    haystack_tokens = set(_tokenize(haystack))
    coverage = sum(1 for token in query_tokens if token in haystack_tokens) / len(query_tokens)
    normalized_query = query.strip().lower()
    title = str(book.get("title") or "").lower()
    exact = 1.0 if normalized_query and normalized_query in title else 0.0
    return _clamp01(0.6 * coverage + 0.4 * exact)


def _search_completeness_component(book: Mapping[str, Any]) -> float:
    checks = (
        bool(book.get("author")),
        book.get("first_published_year") is not None,
        bool(book.get("language")),
        bool(book.get("original_title")),
    )
    return sum(1 for present in checks if present) / len(checks)


def score_search_relevance(book: Mapping[str, Any], query: str) -> RelevanceScore:
    """Считает объяснимую релевантность книги под конкретный поисковый запрос."""
    normalized: dict[str, float] = {
        "text_match": _text_match_component(book, query),
        "trend_signal": _clamp01(_num(book.get("z_score_30")) / 4.0),
        "opinion_evidence": _opinion_component(book),
        "completeness": _search_completeness_component(book),
    }
    raw_values: dict[str, float] = {
        "text_match": round(normalized["text_match"] * 100.0, 1),
        "trend_signal": _num(book.get("z_score_30")),
        "opinion_evidence": _num(
            (book.get("opinion") or {}).get("reviews_total")
            if isinstance(book.get("opinion"), Mapping)
            else 0
        ),
        "completeness": round(normalized["completeness"] * 100.0, 1),
    }
    components = tuple(
        RelevanceComponent(
            code=code,
            label=SEARCH_COMPONENT_LABELS[code],
            raw=raw_values[code],
            normalized=normalized[code],
            weight=SEARCH_WEIGHTS[code],
            contribution=normalized[code] * SEARCH_WEIGHTS[code] * 100.0,
        )
        for code in SEARCH_COMPONENT_LABELS
    )
    total = sum(component.contribution for component in components)

    notes: list[str] = []
    ranked = sorted(components, key=lambda item: item.contribution, reverse=True)
    for component in ranked[:2]:
        if component.contribution <= 0:
            continue
        notes.append(f"{component.label}: вклад {component.contribution:.0f} из 100")
    if normalized["completeness"] < 0.5:
        notes.append("Мало полей: часть сигналов недоступна, оценка занижена")

    return RelevanceScore(
        total=total,
        band=_band(total),
        components=components,
        notes=tuple(notes),
    )


def attach_search_relevance(book: Mapping[str, Any], query: str) -> dict[str, Any]:
    """Возвращает копию книги поиска с полями ``relevance`` и ``systematization``."""
    enriched = dict(book)
    score = score_search_relevance(book, query)
    enriched["relevance"] = score.to_dict()
    enriched["systematization"] = assign_systematization(book, score)
    return enriched


def sort_by_search_relevance(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Стабильно сортирует результаты поиска по убыванию объяснимой оценки."""

    def key(item: Mapping[str, Any]) -> tuple[float, str]:
        payload = item.get("relevance")
        total = _num(payload.get("total")) if isinstance(payload, Mapping) else 0.0
        return (-total, str(item.get("title") or ""))

    return sorted(items, key=key)


def _group_label(dimension: str, key: str, stream_labels: Mapping[str, str]) -> str:
    if dimension == "relevance":
        return BAND_LABELS.get(key, key)
    if dimension == "contour":
        return CONTOUR_LABELS.get(key, key)
    if dimension == "origin":
        return origin_label(key)
    if dimension == "completeness":
        return COMPLETENESS_LABELS.get(key, key)
    if dimension == "stream":
        return stream_labels.get(key, key)
    return key


def build_groups(
    items: Sequence[Mapping[str, Any]],
    dimension: str,
    stream_labels: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Сводит книги в группы по выбранному измерению систематизации."""
    if dimension not in GROUP_DIMENSIONS:
        return []
    labels = stream_labels or {}
    counts: dict[str, int] = {}
    for item in items:
        system = item.get("systematization")
        if not isinstance(system, Mapping):
            continue
        if dimension == "stream":
            key = str(system.get("source") or "")
        elif dimension == "relevance":
            key = str(system.get("band") or "")
        else:
            key = str(system.get(dimension) or "")
        if not key:
            continue
        counts[key] = counts.get(key, 0) + 1
    groups = [
        {
            "dimension": dimension,
            "key": key,
            "label": _group_label(dimension, key, labels),
            "count": count,
        }
        for key, count in counts.items()
    ]
    groups.sort(key=lambda group: (-int(group["count"]), str(group["key"])))
    return groups
