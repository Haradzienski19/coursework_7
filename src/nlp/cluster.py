"""Кластеризация книг по метаданным, направлениям и темам мнений."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import CLUSTER_MAX_CLUSTERS, RANDOM_STATE

# Служебные слова и сырые словоформы, которые не описывают читательскую нишу.
SERVICE_TERMS: frozenset[str] = frozenset(
    {
        "отзыв",
        "отзывы",
        "рейтинг",
        "оценка",
        "оценки",
        "целом",
        "в целом",
        "склоняются",
        "положительным",
        "положительные",
        "отрицательным",
        "нейтральным",
        "лучше",
        "чаще",
        "книга",
        "книги",
        "книг",
        "автор",
        "автора",
        "год",
        "года",
        "годы",
        "unknown",
        "none",
        "null",
        "undefined",
        "неопределено",
        "определено",
        "не",
        "и",
        "в",
    }
)

_TERM_MIN_LENGTH = 3


def clean_terms(terms: tuple[str, ...] | list[str], limit: int | None = None) -> tuple[str, ...]:
    """Убирает служебные слова, дубликаты и мусорные токены из набора терминов."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for term in terms:
        normalized = str(term).strip().lower()
        if len(normalized) < _TERM_MIN_LENGTH:
            continue
        if normalized in SERVICE_TERMS or normalized in seen:
            continue
        if normalized.replace("-", "").isdigit():
            continue
        seen.add(normalized)
        cleaned.append(normalized)
        if limit is not None and len(cleaned) >= limit:
            break
    return tuple(cleaned)


@dataclass(frozen=True, slots=True)
class ClusterBook:
    """Книга с текстовым профилем для кластеризации."""

    book_id: str
    title: str
    text: str
    fallback_key: str
    views_30: int = 0
    ru_share_30: float = 0.0
    world_share_30: float = 0.0


@dataclass(frozen=True, slots=True)
class ClusterAssignment:
    """Результат отнесения книги к кластеру."""

    cluster_id: str
    label: str
    top_terms: tuple[str, ...]
    book_ids: tuple[str, ...]


def _cluster_count(size: int, max_clusters: int) -> int:
    if size <= 1:
        return 1
    estimate = round(sqrt(size))
    return max(2, min(max_clusters, size, estimate))


def _fallback_groups(books: list[ClusterBook]) -> list[ClusterAssignment]:
    grouped: dict[str, list[ClusterBook]] = {}
    for book in books:
        key = book.fallback_key or "без метаданных"
        grouped.setdefault(key, []).append(book)
    groups = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
    assignments: list[ClusterAssignment] = []
    for index, (key, items) in enumerate(groups, start=1):
        assignments.append(
            ClusterAssignment(
                cluster_id=f"cl:{index:03d}",
                label=key,
                top_terms=tuple(part.strip() for part in key.split("|") if part.strip()),
                book_ids=tuple(book.book_id for book in items),
            )
        )
    return assignments


def cluster_books(
    books: list[ClusterBook],
    max_clusters: int = CLUSTER_MAX_CLUSTERS,
    random_state: int = RANDOM_STATE,
) -> list[ClusterAssignment]:
    """Кластеризует книги; при нехватке текста использует fallback по метаданным."""
    if not books:
        return []
    texts = [book.text.strip() for book in books]
    if not any(texts):
        return _fallback_groups(books)

    try:
        vectorizer = TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 1),
            min_df=1,
            sublinear_tf=True,
            lowercase=True,
        )
        matrix = vectorizer.fit_transform(texts)
        if matrix.shape[1] == 0:
            return _fallback_groups(books)
        k = _cluster_count(len(books), max_clusters)
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(matrix)
        terms = vectorizer.get_feature_names_out()
    except Exception:  # noqa: BLE001 - fallback важнее падения витрины
        return _fallback_groups(books)

    assignments: list[ClusterAssignment] = []
    for label_index in range(k):
        indices = np.flatnonzero(labels == label_index)
        if indices.size == 0:
            continue
        centroid = model.cluster_centers_[label_index]
        top_indices = np.argsort(centroid)[::-1][:6]
        raw_terms = tuple(str(terms[index]) for index in top_indices if centroid[index] > 0)
        top_terms = clean_terms(raw_terms, limit=4)
        members = [books[index] for index in indices]
        fallback = _dominant_fallback(members)
        label = " · ".join(top_terms[:3]) or fallback or "кластер"
        assignments.append(
            ClusterAssignment(
                cluster_id=f"cl:{len(assignments) + 1:03d}",
                label=label,
                top_terms=top_terms,
                book_ids=tuple(book.book_id for book in members),
            )
        )
    assignments.sort(key=lambda item: (-len(item.book_ids), item.cluster_id))
    return assignments


def _dominant_fallback(books: list[ClusterBook]) -> str:
    counts: dict[str, int] = {}
    for book in books:
        key = book.fallback_key or "без метаданных"
        counts[key] = counts.get(key, 0) + 1
    return max(counts, key=counts.get) if counts else ""
