"""Сбор фактов для карточек «Почему»: метрики, триггеры и мнения."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence

from src.config import EXPERT_MAX_REVIEW_EXAMPLES, EXPERT_REVIEW_SNIPPET_CHARS
from src.expert.contrast import ContrastResult, tokenize
from src.expert.evidence import Evidence, stable_fact_id
from src.expert.models import AdaptationInfo, BookContext, BookProfile
from src.nlp.text_clean import normalize_whitespace
from src.trends.classifier import stream_label
from src.utils.urls import clean_label

LOGGER = logging.getLogger(__name__)

NOBEL_LITERATURE_URL = "https://www.nobelprize.org/prizes/literature/"
MAX_AWARD_FACTS = 3
MAX_DIRECTION_FACTS = 3
MAX_ADAPTATION_FACTS = 3
SNIPPET_RE = re.compile(r"\s+")
# Служебная шапка «Лабиринта»: «Товар куплен ... Рецензий N • Оценок ... Рейтинг ...».
LABIRINT_PREAMBLE = re.compile(
    r"^\s*Товар куплен.{0,200}?Рейтинг\s*[+-]?\d+\s*",
    re.DOTALL,
)


def _fact(
    profile: BookProfile,
    fact_type: str,
    key: str,
    statement: str,
    source_kind: str,
    source_name: str | None,
    source_url: str | None,
    payload: dict[str, object],
    confidence: float = 1.0,
) -> Evidence:
    return Evidence(
        fact_id=stable_fact_id(profile.book_id, fact_type, key),
        book_id=profile.book_id,
        fact_type=fact_type,
        statement=statement,
        source_kind=source_kind,
        source_name=source_name,
        source_url=source_url,
        payload=payload,
        confidence=confidence,
    )


def metadata_fact(profile: BookProfile) -> Evidence:
    """Базовые сведения о книге с ссылкой на энциклопедический источник."""
    url = profile.best_url()
    year = profile.first_published_year or "год неизвестен"
    language = profile.original_language or "язык не указан"
    translation = "есть" if profile.has_ru_translation else "нет"
    author = clean_label(profile.author_name, "автор не указан") or "автор не указан"
    statement = (
        f"{profile.title} — {author}; первая публикация: {year}; "
        f"оригинальный язык: {language}; перевод на русский: {translation}."
    )
    source_kind = "external" if url else "internal"
    source_name = "Wikidata" if profile.wikidata_id else "Wikipedia" if url else "dim_book"
    return _fact(
        profile,
        "metadata",
        "profile",
        statement,
        source_kind,
        source_name,
        url,
        {
            "title": profile.title,
            "author": profile.author_name,
            "first_published_year": profile.first_published_year,
            "original_language": profile.original_language,
            "has_ru_translation": profile.has_ru_translation,
            "discovery_source": profile.discovery_source,
        },
    )


def metric_facts(context: BookContext) -> list[Evidence]:
    """Факты о Z_30, ускорении, контурах и направлении."""
    facts: list[Evidence] = []
    features = context.features
    if features is not None:
        statement = (
            f"Z_30={features.z_score_30:.2f}, A_7/30={features.accel_7_30:.2f}, "
            f"persistence_30={features.persistence_30:.2f}; просмотры за 30 дней: "
            f"{features.views_30}, за год: {features.views_365}; доли: RU "
            f"{features.ru_share_30:.0%}, мир {features.world_share_30:.0%}."
        )
        source_name = "mart_book_trend" if context.trend else "fact_interest_daily"
        facts.append(
            _fact(
                context.profile,
                "metric",
                "window",
                statement,
                "internal",
                source_name,
                None,
                {
                    "z_score_30": round(features.z_score_30, 4),
                    "accel_7_30": round(features.accel_7_30, 4),
                    "persistence_30": round(features.persistence_30, 3),
                    "views_30": features.views_30,
                    "views_365": features.views_365,
                    "ru_share_30": round(features.ru_share_30, 4),
                    "world_share_30": round(features.world_share_30, 4),
                },
            )
        )
    if context.trend is not None:
        trend = context.trend
        flags = ", ".join(trend.flags) if trend.flags else "нет"
        statement = (
            f"Детектор отнёс книгу к потоку «{stream_label(trend.stream)}» "
            f"(score {trend.score:.2f}, ранг {trend.rank or 'без ранга'}); флаги: {flags}."
        )
        facts.append(
            _fact(
                context.profile,
                "trend_signal",
                trend.run_id,
                statement,
                "internal",
                "mart_book_trend",
                None,
                {
                    "stream": trend.stream,
                    "score": trend.score,
                    "rank": trend.rank,
                    "flags": list(trend.flags),
                },
            )
        )
    return facts


def external_facts(
    context: BookContext,
    as_of: int,
    adaptations: Sequence[AdaptationInfo] = (),
) -> list[Evidence]:
    """Триггеры: награды, юбилей, нобелевский контекст и экранизации."""
    profile = context.profile
    url = profile.best_url()
    facts: list[Evidence] = []

    for index, award in enumerate(profile.awards[:MAX_AWARD_FACTS]):
        if not url:
            break
        facts.append(
            _fact(
                profile,
                "award",
                f"{index}:{award}",
                f"В Wikidata у произведения указана награда или премия: {award}.",
                "external",
                "Wikidata",
                url,
                {"award": award},
            )
        )

    year = profile.first_published_year
    as_of_year = as_of // 10000
    if year is not None and url:
        age = as_of_year - year
        if age > 0 and age % 5 == 0:
            facts.append(
                _fact(
                    profile,
                    "anniversary",
                    str(age),
                    f"В {as_of_year} году исполняется {age} лет с первой публикации "
                    f"произведения ({year}).",
                    "external",
                    "Wikidata",
                    url,
                    {"years": age, "first_published_year": year},
                )
            )

    if profile.discovery_source == "nobel":
        facts.append(
            _fact(
                profile,
                "nobel_context",
                "nobel",
                "Произведение обнаружено через NobelPrize.org API в контексте "
                "произведений нобелевских лауреатов по литературе.",
                "external",
                "NobelPrize.org",
                NOBEL_LITERATURE_URL,
                {"discovery_source": profile.discovery_source},
            )
        )

    for adaptation in adaptations[:MAX_ADAPTATION_FACTS]:
        suffix = f" ({adaptation.year})" if adaptation.year else ""
        facts.append(
            _fact(
                profile,
                "adaptation",
                adaptation.film_qid,
                f"По произведению есть экранизация: {adaptation.film_label}{suffix}.",
                "external",
                "Wikidata",
                f"https://www.wikidata.org/wiki/{adaptation.film_qid}",
                {
                    "film_qid": adaptation.film_qid,
                    "film_label": adaptation.film_label,
                    "year": adaptation.year,
                },
            )
        )
    return facts


def direction_facts(context: BookContext) -> list[Evidence]:
    """Факты о попадании книги в тренд направления."""
    facts: list[Evidence] = []
    for direction in context.directions[:MAX_DIRECTION_FACTS]:
        rank = direction.rank if direction.rank is not None else "без ранга"
        statement = (
            f"Книга входит в тренд направления «{direction.label()}» "
            f"(ранг {rank}, score {direction.score:.2f}, трендовых книг "
            f"{direction.trend_books})."
        )
        facts.append(
            _fact(
                context.profile,
                "direction",
                direction.direction_id,
                statement,
                "internal",
                "mart_direction_trend",
                None,
                {
                    "direction_id": direction.direction_id,
                    "label": direction.label(),
                    "rank": direction.rank,
                    "score": direction.score,
                    "trend_books": direction.trend_books,
                },
            )
        )
    return facts


def _theme_names(themes: Sequence[dict[str, object]]) -> list[str]:
    """Уникальные непустые названия тем с сохранением порядка."""
    names: list[str] = []
    seen: set[str] = set()
    for theme in themes:
        name = str(theme.get("theme") or "").strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names


def opinion_facts(context: BookContext) -> list[Evidence]:
    """Факты о тональности, темах и покрытии отзывов."""
    opinion = context.opinion
    if opinion is None:
        return []
    facts: list[Evidence] = []
    if opinion.reviews_total > 0:
        statement = (
            f"Отзывов: {opinion.reviews_total}; положительных "
            f"{opinion.positive_share:.0f}%, нейтральных {opinion.neutral_share:.0f}%, "
            f"отрицательных {opinion.negative_share:.0f}% "
            f"(тональность: {opinion.sentiment_source})."
        )
    else:
        statement = "Отзывы читателей по книге не найдены."
    facts.append(
        _fact(
            context.profile,
            "opinion",
            opinion.run_id,
            statement,
            "internal",
            "mart_book_opinion",
            None,
            {
                "reviews_total": opinion.reviews_total,
                "positive_share": opinion.positive_share,
                "neutral_share": opinion.neutral_share,
                "negative_share": opinion.negative_share,
                "sentiment_source": opinion.sentiment_source,
                "coverage_note": opinion.coverage_note,
            },
        )
    )

    positive_names = _theme_names(opinion.themes_positive)
    negative_names = _theme_names(opinion.themes_negative)
    shared_names = [name for name in positive_names if name in set(negative_names)]

    if positive_names:
        statement = "В положительных отзывах чаще отмечают: " + ", ".join(positive_names[:5]) + "."
        if shared_names:
            statement += (
                " Темы " + ", ".join(shared_names[:3]) + " звучат и в похвале, и в критике, "
                "но с разным контекстом."
            )
        facts.append(
            _fact(
                context.profile,
                "theme",
                "positive",
                statement,
                "internal",
                "mart_book_opinion",
                None,
                {
                    "polarity": "positive",
                    "themes": [dict(theme) for theme in opinion.themes_positive[:5]],
                    "shared_with_negative": shared_names,
                },
            )
        )
    if negative_names:
        statement = "В критических отзывах чаще отмечают: " + ", ".join(negative_names[:5]) + "."
        if shared_names:
            statement += " Совпадает с похвалой по темам: " + ", ".join(shared_names[:3]) + "."
        facts.append(
            _fact(
                context.profile,
                "theme",
                "negative",
                statement,
                "internal",
                "mart_book_opinion",
                None,
                {
                    "polarity": "negative",
                    "themes": [dict(theme) for theme in opinion.themes_negative[:5]],
                    "shared_with_positive": shared_names,
                },
            )
        )
    if opinion.topics:
        keywords = [
            ", ".join(str(word) for word in topic.get("keywords", [])[:5])
            for topic in opinion.topics[:3]
        ]
        keywords = [item for item in keywords if item]
        if keywords:
            facts.append(
                _fact(
                    context.profile,
                    "topic",
                    "nmf",
                    "Темы NMF: " + "; ".join(keywords) + ".",
                    "internal",
                    "mart_book_opinion",
                    None,
                    {"topics": [dict(topic) for topic in opinion.topics[:3]]},
                )
            )
    return facts


def _normalize_review(text: str) -> str:
    cleaned = SNIPPET_RE.sub(" ", normalize_whitespace(text)).strip()
    return LABIRINT_PREAMBLE.sub("", cleaned).strip()


def _snippet(text: str, limit: int = EXPERT_REVIEW_SNIPPET_CHARS) -> str:
    cleaned = _normalize_review(text)
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def _snippet_around(
    text: str,
    term: str,
    limit: int = EXPERT_REVIEW_SNIPPET_CHARS,
) -> str:
    """Фрагмент отзыва вокруг найденного контрастного слова."""
    cleaned = _normalize_review(text)
    if len(cleaned) <= limit:
        return cleaned
    position = cleaned.lower().find(term.lower())
    if position < 0:
        return _snippet(cleaned, limit)
    start = max(0, position - limit // 3)
    end = min(len(cleaned), start + limit)
    start = max(0, end - limit)
    snippet = cleaned[start:end].strip()
    if start > 0:
        snippet = "…" + snippet
    if end < len(cleaned):
        snippet = snippet + "…"
    return snippet


def _term_in_text(term: str, text: str) -> bool:
    if " " in term:
        return term in text.lower()
    return term in set(tokenize(text))


def review_example_facts(
    context: BookContext,
    contrast: ContrastResult,
    max_examples: int = EXPERT_MAX_REVIEW_EXAMPLES,
) -> list[Evidence]:
    """Подбирает примеры отзывов для контрастных слов."""
    terms: list[str] = []
    for term in contrast.book_vs_background:
        terms.append(term.term)
    for term in contrast.praise_terms:
        terms.append(term.term)
    for term in contrast.criticism_terms:
        terms.append(term.term)

    examples: list[Evidence] = []
    used_hashes: set[str] = set()
    for term in terms:
        if len(examples) >= max_examples:
            break
        for review in sorted(context.reviews, key=lambda item: (item.source_id, item.text_hash)):
            if review.text_hash in used_hashes:
                continue
            normalized = _normalize_review(review.text)
            if not review.source_url or not _term_in_text(term, normalized):
                continue
            used_hashes.add(review.text_hash)
            examples.append(
                _fact(
                    context.profile,
                    "review_example",
                    review.text_hash,
                    f"Пример отзыва ({review.source_id}): «{_snippet_around(normalized, term)}»",
                    "review",
                    review.source_id,
                    review.source_url,
                    {"term": term, "text_hash": review.text_hash},
                    confidence=0.9,
                )
            )
            break
    return examples


def contrast_facts(context: BookContext, contrast: ContrastResult) -> list[Evidence]:
    """Факты контраста: книга против фона и похвала против критики."""
    facts: list[Evidence] = []
    background_terms = [term.term for term in contrast.book_vs_background]
    if background_terms:
        facts.append(
            _fact(
                context.profile,
                "contrast",
                "background",
                "По сравнению с фоном книгу чаще описывают словами: "
                + ", ".join(background_terms)
                + ".",
                "internal",
                "review_raw",
                None,
                {"terms": [term.to_dict() for term in contrast.book_vs_background]},
            )
        )
    praise = [term.term for term in contrast.praise_terms]
    criticism = [term.term for term in contrast.criticism_terms]
    if praise or criticism:
        parts: list[str] = []
        if praise:
            parts.append("в похвале — " + ", ".join(praise))
        if criticism:
            parts.append("в критике — " + ", ".join(criticism))
        facts.append(
            _fact(
                context.profile,
                "contrast",
                "polarity",
                "Контраст полярностей: " + "; ".join(parts) + ".",
                "internal",
                "review_raw",
                None,
                {
                    "praise": [term.to_dict() for term in contrast.praise_terms],
                    "criticism": [term.to_dict() for term in contrast.criticism_terms],
                },
            )
        )
    return facts


def build_all_facts(
    context: BookContext,
    as_of: int,
    adaptations: Sequence[AdaptationInfo] = (),
    contrast: ContrastResult | None = None,
    max_review_examples: int = EXPERT_MAX_REVIEW_EXAMPLES,
) -> list[Evidence]:
    """Собирает все факты книги в стабильном порядке."""
    facts: list[Evidence] = [metadata_fact(context.profile)]
    facts.extend(metric_facts(context))
    facts.extend(external_facts(context, as_of, adaptations))
    facts.extend(direction_facts(context))
    facts.extend(opinion_facts(context))
    if contrast is not None:
        facts.extend(contrast_facts(context, contrast))
        facts.extend(review_example_facts(context, contrast, max_examples=max_review_examples))
    return facts
