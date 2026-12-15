"""Тематическое моделирование NMF по корпусу отзывов."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import RANDOM_STATE

LOGGER = logging.getLogger(__name__)

TOP_WORDS = 10
# Порог пересечения наборов ключевых слов, выше которого темы считаются почти
# идентичными и дубликат отбрасывается.
TOPIC_DUPLICATE_OVERLAP = 0.6


@dataclass(frozen=True, slots=True)
class Topic:
    topic_id: int
    keywords: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TopicModelResult:
    topics: list[Topic]
    document_topics: list[int]


def _dedupe_topics(
    topics: list[Topic],
    threshold: float = TOPIC_DUPLICATE_OVERLAP,
) -> tuple[list[Topic], dict[int, int]]:
    """Убирает почти идентичные темы, возвращая их и карту старых id в новые.

    Две темы считаются дубликатами, если их наборы ключевых слов совпадают
    не менее чем на ``threshold``. Документы отброшенной темы переносятся к
    первой близкой.
    """
    kept: list[Topic] = []
    kept_terms: list[set[str]] = []
    remap: dict[int, int] = {}
    for topic in topics:
        terms = set(topic.keywords)
        duplicate_of: int | None = None
        if terms:
            for index, existing in enumerate(kept_terms):
                if existing and len(terms & existing) / len(terms) >= threshold:
                    duplicate_of = index
                    break
        if duplicate_of is None:
            remap[topic.topic_id] = len(kept)
            kept.append(Topic(topic_id=len(kept), keywords=topic.keywords))
            kept_terms.append(terms)
        else:
            remap[topic.topic_id] = duplicate_of
    return kept, remap


def run_topic_modeling(
    texts: Sequence[str],
    n_topics: int = 5,
    max_features: int = 1500,
    stop_words: Sequence[str] | str | None = "english",
) -> TopicModelResult:
    """Выделяет темы методом NMF поверх TF-IDF."""
    if not texts:
        return TopicModelResult(topics=[], document_topics=[])

    if stop_words is not None and not isinstance(stop_words, str):
        stop_words = list(stop_words)

    min_df = 2 if len(texts) >= 2 else 1
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words=stop_words,
        min_df=min_df,
        # Токены начинаются с буквы: числа и даты из интерфейса отзывов не темы.
        token_pattern=r"(?u)\b[^\W\d_]\w+\b",
    )
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError:
        LOGGER.warning("После фильтрации не осталось термов, темы не построены")
        return TopicModelResult(topics=[], document_topics=[])
    if matrix.shape[0] < 2 or matrix.shape[1] == 0:
        LOGGER.warning("Недостаточно данных для NMF, темы не построены")
        return TopicModelResult(topics=[], document_topics=[])

    components = min(n_topics, matrix.shape[0], matrix.shape[1])
    model = NMF(
        n_components=components,
        random_state=RANDOM_STATE,
        init="nndsvd",
        l1_ratio=0.5,
        max_iter=400,
    )
    weights = model.fit_transform(matrix)
    features = vectorizer.get_feature_names_out()

    raw_topics: list[Topic] = []
    for topic_id, component in enumerate(model.components_):
        top_indices = component.argsort()[: -TOP_WORDS - 1 : -1]
        keywords = tuple(str(features[index]) for index in top_indices)
        raw_topics.append(Topic(topic_id=topic_id, keywords=keywords))

    topics, remap = _dedupe_topics(raw_topics)
    document_topics = [remap[int(index)] for index in weights.argmax(axis=1)]
    return TopicModelResult(topics=topics, document_topics=document_topics)


def topic_weights(result: TopicModelResult) -> np.ndarray:
    """Возвращает доли документов, отнесённых к каждой теме."""
    if not result.document_topics:
        return np.zeros(0)
    counts = np.bincount(result.document_topics, minlength=len(result.topics))
    return counts / max(1, counts.sum())
