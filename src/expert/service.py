"""Оркестрация экспертного слоя: контекст книг -> факты -> карточки -> витрины."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from src.config import OPINION_USE_TRANSFORMER
from src.expert.cards import build_card
from src.expert.config import DEFAULT_SETTINGS, ExpertSettings
from src.expert.contrast import ContrastResult, compare_reviews, tokenize
from src.expert.evidence import Evidence, WhyCard, serialize_verification, validate_card
from src.expert.llm import OllamaGenerator, generate_card_with_fallback
from src.expert.models import (
    AdaptationInfo,
    BookContext,
    BookProfile,
    DirectionInfo,
    OpinionInfo,
    ReviewSample,
    TrendInfo,
)
from src.expert.triggers import build_all_facts
from src.nlp.sentiment import SentimentClassifier
from src.olap.db import OlapDatabase
from src.olap.queries import DateLike
from src.trends.features import BookFeatures, load_features, resolve_as_of

LOGGER = logging.getLogger(__name__)

REVIEW_DATE_NOTE = (
    "В снимке хранится только дата сбора отзыва, а не дата написания, "
    "поэтому контраст построен без временного среза «до/после тренда»."
)


@dataclass(frozen=True, slots=True)
class BookExplanation:
    """Результат по одной книге: карточка, факты и проверка."""

    book_id: str
    title: str
    stream: str | None
    as_of: int
    card: WhyCard
    facts: tuple[Evidence, ...]
    contrast: ContrastResult | None
    valid: bool
    errors: tuple[str, ...]
    llm_used: bool

    @property
    def claims_total(self) -> int:
        return self.card.claims_total()

    @property
    def claims_verified(self) -> int:
        return self.claims_total if self.valid else 0

    def evidence_by_id(self) -> dict[str, Evidence]:
        return {fact.fact_id: fact for fact in self.facts}

    def to_dict(self) -> dict[str, Any]:
        evidence = self.evidence_by_id()
        return {
            "book_id": self.book_id,
            "title": self.title,
            "stream": self.stream,
            "as_of": self.as_of,
            "valid": self.valid,
            "llm_used": self.llm_used,
            "claims_total": self.claims_total,
            "claims_verified": self.claims_verified,
            "contrast": self.contrast.to_dict() if self.contrast else None,
            "card": self.card.to_dict(evidence),
            "facts": [fact.summary() for fact in self.facts],
            "errors": list(self.errors),
        }


@dataclass(frozen=True, slots=True)
class ExplainReport:
    """Результат одного прогона экспертного слоя."""

    run_id: str
    as_of: int
    trend_run_id: str | None
    opinion_run_id: str | None
    settings: ExpertSettings
    explanations: tuple[BookExplanation, ...]
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, top: int | None = None) -> dict[str, Any]:
        books = self.explanations if top is None else self.explanations[:top]
        return {
            "run_id": self.run_id,
            "as_of": self.as_of,
            "trend_run_id": self.trend_run_id,
            "opinion_run_id": self.opinion_run_id,
            "settings": self.settings.to_dict(),
            "stats": self.stats,
            "books": [explanation.to_dict() for explanation in books],
        }


def _new_run_id() -> str:
    return f"expert:{datetime.now().strftime('%Y%m%dT%H%M%S')}:{uuid.uuid4().hex[:6]}"


def _latest_run_id(db: OlapDatabase, table: str) -> str | None:
    value = db.scalar(f"SELECT MAX(run_id) FROM {table}")
    return str(value) if value is not None else None


def select_targets(db: OlapDatabase, limit: int | None = None) -> list[str]:
    """Трендовые книги последнего прогона плюс нобелевские кейсы до лимита."""
    trend_rows = db.query(
        """
        SELECT book_id FROM mart_book_trend
        WHERE run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        ORDER BY rank
        """
    )
    nobel_rows = db.query(
        """
        SELECT book_id FROM dim_book
        WHERE discovery_source = 'nobel'
          AND book_id NOT IN (
              SELECT book_id FROM mart_book_trend
              WHERE run_id = (SELECT MAX(run_id) FROM mart_book_trend)
          )
        ORDER BY book_id
        """
    )
    target_ids: list[str] = []
    seen: set[str] = set()
    for row in (*trend_rows, *nobel_rows):
        book_id = str(row["book_id"])
        if book_id in seen:
            continue
        seen.add(book_id)
        target_ids.append(book_id)
    if limit is not None and limit > 0:
        target_ids = target_ids[:limit]
    return target_ids


def _placeholders(values: Sequence[str]) -> str:
    return ", ".join("?" for _ in values)


def load_profiles(db: OlapDatabase, book_ids: Sequence[str]) -> dict[str, BookProfile]:
    if not book_ids:
        return {}
    rows = db.query(
        f"""
        SELECT b.book_id, b.title, b.author_id, a.name AS author_name,
               b.first_published_year, b.inception_year, b.year_basis, b.age_category,
               b.original_language, b.has_ru_translation, b.discovery_source,
               b.wikidata_id, b.wikipedia_url_ru, b.wikipedia_url_en, a.awards
        FROM dim_book AS b
        LEFT JOIN dim_author AS a ON a.author_id = b.author_id
        WHERE b.book_id IN ({_placeholders(book_ids)})
        """,
        list(book_ids),
    )
    profiles: dict[str, BookProfile] = {}
    for row in rows:
        awards = tuple(str(item) for item in (row["awards"] or []))
        profiles[str(row["book_id"])] = BookProfile(
            book_id=str(row["book_id"]),
            title=str(row["title"]),
            author_id=row["author_id"],
            author_name=row["author_name"],
            first_published_year=_optional_int(row["first_published_year"]),
            inception_year=_optional_int(row["inception_year"]),
            year_basis=str(row["year_basis"] or "unknown"),
            age_category=str(row["age_category"] or "unknown"),
            original_language=row["original_language"],
            has_ru_translation=bool(row["has_ru_translation"]),
            discovery_source=str(row["discovery_source"]),
            wikidata_id=row["wikidata_id"],
            wikipedia_url_ru=row["wikipedia_url_ru"],
            wikipedia_url_en=row["wikipedia_url_en"],
            awards=awards,
        )
    return profiles


def load_trends(db: OlapDatabase, run_id: str | None) -> dict[str, TrendInfo]:
    if not run_id:
        return {}
    rows = db.query(
        """
        SELECT run_id, as_of, book_id, stream, score, rank, z_score_30, accel_7_30,
               views_30, views_365, ru_share_30, world_share_30, flags
        FROM mart_book_trend WHERE run_id = ?
        """,
        [run_id],
    )
    trends: dict[str, TrendInfo] = {}
    for row in rows:
        flags = tuple(item for item in str(row["flags"] or "").split(",") if item)
        trends[str(row["book_id"])] = TrendInfo(
            run_id=str(row["run_id"]),
            as_of=int(row["as_of"]),
            stream=str(row["stream"]),
            score=float(row["score"] or 0.0),
            rank=_optional_int(row["rank"]),
            z_score_30=float(row["z_score_30"] or 0.0),
            accel_7_30=float(row["accel_7_30"] or 0.0),
            views_30=int(row["views_30"] or 0),
            views_365=int(row["views_365"] or 0),
            ru_share_30=float(row["ru_share_30"] or 0.0),
            world_share_30=float(row["world_share_30"] or 0.0),
            flags=flags,
        )
    return trends


def load_opinions(db: OlapDatabase, run_id: str | None) -> dict[str, OpinionInfo]:
    if not run_id:
        return {}
    rows = db.query(
        """
        SELECT run_id, as_of, book_id, reviews_total, positive, neutral, negative,
               positive_share, neutral_share, negative_share, sentiment_source,
               themes_pos_json, themes_neg_json, topics_json, theme_summary,
               sources_json, coverage_note
        FROM mart_book_opinion WHERE run_id = ?
        """,
        [run_id],
    )
    opinions: dict[str, OpinionInfo] = {}
    for row in rows:
        opinions[str(row["book_id"])] = OpinionInfo(
            run_id=str(row["run_id"]),
            as_of=int(row["as_of"]),
            reviews_total=int(row["reviews_total"] or 0),
            positive=int(row["positive"] or 0),
            neutral=int(row["neutral"] or 0),
            negative=int(row["negative"] or 0),
            positive_share=float(row["positive_share"] or 0.0),
            neutral_share=float(row["neutral_share"] or 0.0),
            negative_share=float(row["negative_share"] or 0.0),
            sentiment_source=str(row["sentiment_source"] or "unknown"),
            themes_positive=tuple(_loads_list(row["themes_pos_json"])),
            themes_negative=tuple(_loads_list(row["themes_neg_json"])),
            topics=tuple(_loads_list(row["topics_json"])),
            theme_summary=str(row["theme_summary"] or ""),
            sources=tuple(str(item) for item in _loads_list(row["sources_json"])),
            coverage_note=row["coverage_note"],
        )
    return opinions


def load_directions(
    db: OlapDatabase,
    direction_run_id: str | None,
    book_ids: Sequence[str],
) -> dict[str, list[DirectionInfo]]:
    if not direction_run_id or not book_ids:
        return {}
    rows = db.query(
        f"""
        SELECT bd.book_id, bd.direction_id, d.macro_region, d.genre, d.form,
               m.score, m.trend_books, m.rank
        FROM bridge_book_direction AS bd
        JOIN dim_direction AS d ON d.direction_id = bd.direction_id
        JOIN mart_direction_trend AS m
          ON m.direction_id = bd.direction_id AND m.run_id = ?
        WHERE bd.book_id IN ({_placeholders(book_ids)})
        ORDER BY bd.book_id, m.rank
        """,
        [direction_run_id, *book_ids],
    )
    directions: dict[str, list[DirectionInfo]] = {}
    for row in rows:
        directions.setdefault(str(row["book_id"]), []).append(
            DirectionInfo(
                direction_id=str(row["direction_id"]),
                macro_region=row["macro_region"],
                genre=row["genre"],
                form=row["form"],
                rank=_optional_int(row["rank"]),
                score=float(row["score"] or 0.0),
                trend_books=int(row["trend_books"] or 0),
            )
        )
    return directions


def load_reviews(db: OlapDatabase, book_ids: Sequence[str]) -> dict[str, list[ReviewSample]]:
    if not book_ids:
        return {}
    rows = db.query(
        f"""
        SELECT book_id, source_id, source_url, language, text_hash, review_text
        FROM review_raw
        WHERE book_id IN ({_placeholders(book_ids)})
        ORDER BY book_id, source_id, text_hash
        """,
        list(book_ids),
    )
    reviews: dict[str, list[ReviewSample]] = {}
    for row in rows:
        reviews.setdefault(str(row["book_id"]), []).append(
            ReviewSample(
                source_id=str(row["source_id"]),
                source_url=str(row["source_url"] or ""),
                text=str(row["review_text"]),
                text_hash=str(row["text_hash"]),
                language=row["language"],
            )
        )
    return reviews


def build_contexts(
    db: OlapDatabase,
    book_ids: Sequence[str],
    *,
    as_of: int,
    trend_run_id: str | None,
    opinion_run_id: str | None,
    direction_run_id: str | None,
    classifier: SentimentClassifier | None = None,
    features_by_id: Mapping[str, BookFeatures] | None = None,
) -> dict[str, BookContext]:
    """Собирает контекст каждой книги из витрин и сырых отзывов."""
    profiles = load_profiles(db, book_ids)
    trends = load_trends(db, trend_run_id)
    opinions = load_opinions(db, opinion_run_id)
    directions = load_directions(db, direction_run_id, book_ids)
    reviews = load_reviews(db, book_ids)

    if features_by_id is None:
        features_by_id = {item.book_id: item for item in load_features(db, as_of)}

    engine = classifier or SentimentClassifier(use_transformer=OPINION_USE_TRANSFORMER)
    contexts: dict[str, BookContext] = {}
    for book_id in book_ids:
        profile = profiles.get(book_id)
        if profile is None:
            continue
        book_reviews = tuple(reviews.get(book_id, []))
        texts = [review.text for review in book_reviews]
        polarities = tuple(engine.classify(texts)) if texts else ()
        contexts[book_id] = BookContext(
            profile=profile,
            features=features_by_id.get(book_id),
            trend=trends.get(book_id),
            opinion=opinions.get(book_id),
            directions=tuple(directions.get(book_id, [])),
            reviews=book_reviews,
            polarities=polarities,
        )
    return contexts


def _extra_stopwords(context: BookContext) -> tuple[str, ...]:
    words = tokenize(context.profile.title)
    if context.profile.author_name:
        words.extend(tokenize(context.profile.author_name))
    return tuple(sorted(set(words)))


def explain_contexts(
    contexts: Sequence[BookContext],
    *,
    as_of: int,
    settings: ExpertSettings = DEFAULT_SETTINGS,
    trend_run_id: str | None = None,
    opinion_run_id: str | None = None,
    adaptations_by_book: Mapping[str, Sequence[AdaptationInfo]] | None = None,
    generator: OllamaGenerator | None = None,
) -> ExplainReport:
    """Строит факты и карточки для готовых контекстов (без обращения к сети)."""
    explanations: list[BookExplanation] = []
    adaptations_map = adaptations_by_book or {}

    for context in contexts:
        book_texts = [review.text for review in context.reviews]
        positive_texts = [
            review.text
            for review, polarity in zip(context.reviews, context.polarities, strict=False)
            if polarity == "positive"
        ]
        negative_texts = [
            review.text
            for review, polarity in zip(context.reviews, context.polarities, strict=False)
            if polarity == "negative"
        ]
        other_texts = [
            text
            for other in contexts
            if other.profile.book_id != context.profile.book_id
            for text in (review.text for review in other.reviews)
        ]
        contrast = compare_reviews(
            book_texts,
            other_texts,
            positive_texts,
            negative_texts,
            extra_stopwords=_extra_stopwords(context),
            top_n=settings.top_terms,
            min_count=settings.min_term_count,
        )
        facts = build_all_facts(
            context,
            as_of,
            adaptations=adaptations_map.get(context.profile.book_id, ()),
            contrast=contrast,
            max_review_examples=settings.max_review_examples,
        )
        evidence_by_id = {fact.fact_id: fact for fact in facts}
        deterministic = build_card(context, facts, contrast, as_of=as_of)
        card, llm_used = generate_card_with_fallback(
            generator, context, deterministic, evidence_by_id
        )
        valid, errors = validate_card(card, evidence_by_id)
        if not valid:
            LOGGER.warning(
                "Карточка %s не прошла проверку: %s",
                context.profile.book_id,
                "; ".join(errors),
            )
        explanations.append(
            BookExplanation(
                book_id=context.profile.book_id,
                title=context.profile.title,
                stream=context.trend.stream if context.trend else None,
                as_of=as_of,
                card=card,
                facts=tuple(facts),
                contrast=contrast,
                valid=valid,
                errors=tuple(errors),
                llm_used=llm_used,
            )
        )

    stats: dict[str, Any] = {
        "books_targeted": len(explanations),
        "cards_verified": sum(1 for item in explanations if item.valid),
        "facts_total": sum(len(item.facts) for item in explanations),
        "with_opinions": sum(1 for item in explanations if item.card.coverage.get("opinions")),
        "with_contrast": sum(
            1 for item in explanations if item.contrast is not None and not item.contrast.is_empty
        ),
        "llm_cards": sum(1 for item in explanations if item.llm_used),
    }
    LOGGER.info(
        "Карточки на %s: целей %s, проверено %s, фактов %s",
        as_of,
        stats["books_targeted"],
        stats["cards_verified"],
        stats["facts_total"],
    )
    return ExplainReport(
        run_id=_new_run_id(),
        as_of=as_of,
        trend_run_id=trend_run_id,
        opinion_run_id=opinion_run_id,
        settings=settings,
        explanations=tuple(explanations),
        stats=stats,
    )


def write_report(db: OlapDatabase, report: ExplainReport) -> None:
    """Заменяет витрины прогона (идемпотентно по ``run_id``)."""
    db.execute("DELETE FROM explain_fact WHERE run_id = ?", [report.run_id])
    db.execute("DELETE FROM mart_book_explain WHERE run_id = ?", [report.run_id])

    db.insert_rows(
        "expert_run",
        [
            {
                "run_id": report.run_id,
                "as_of": report.as_of,
                "trend_run_id": report.trend_run_id,
                "opinion_run_id": report.opinion_run_id,
                "books_targeted": report.stats.get("books_targeted", 0),
                "cards_built": len(report.explanations),
                "cards_verified": report.stats.get("cards_verified", 0),
                "facts_total": report.stats.get("facts_total", 0),
                "llm_used": 1 if report.stats.get("llm_cards", 0) else 0,
                "status": "ok",
                "notes": REVIEW_DATE_NOTE,
            }
        ],
        key_columns=["run_id"],
    )

    fact_rows: list[dict[str, Any]] = []
    card_rows: list[dict[str, Any]] = []
    for explanation in report.explanations:
        evidence = explanation.evidence_by_id()
        for fact in explanation.facts:
            fact_rows.append(fact.to_row(report.run_id))
        contrast_json = (
            json.dumps(explanation.contrast.to_dict(), ensure_ascii=False)
            if explanation.contrast is not None
            else None
        )
        card_rows.append(
            {
                "run_id": report.run_id,
                "as_of": explanation.as_of,
                "book_id": explanation.book_id,
                "stream": explanation.stream,
                "title_snapshot": explanation.title,
                "trigger_count": int(explanation.card.coverage.get("external_triggers", 0)),
                "contrast_json": contrast_json,
                "card_json": json.dumps(explanation.card.to_dict(evidence), ensure_ascii=False),
                "sources_json": json.dumps(explanation.card.sources(evidence), ensure_ascii=False),
                "claims_total": explanation.claims_total,
                "claims_verified": explanation.claims_verified,
                "verification_json": serialize_verification(explanation.errors),
                "coverage_note": _coverage_note(explanation),
                "llm_used": explanation.llm_used,
            }
        )

    db.insert_rows("explain_fact", fact_rows, key_columns=["run_id", "fact_id"])
    db.insert_rows("mart_book_explain", card_rows, key_columns=["run_id", "book_id"])


def _coverage_note(explanation: BookExplanation) -> str:
    parts: list[str] = []
    coverage = explanation.card.coverage
    if not coverage.get("opinions"):
        parts.append("отзывы читателей отсутствуют")
    elif coverage.get("contrast_note"):
        parts.append(str(coverage["contrast_note"]))
    if coverage.get("opinion_note"):
        parts.append(str(coverage["opinion_note"]))
    parts.append(REVIEW_DATE_NOTE)
    return "; ".join(parts)


def resolve_expert_as_of(db: OlapDatabase, as_of: DateLike = None) -> int:
    if as_of is not None:
        return resolve_as_of(db, as_of)
    latest = db.scalar("SELECT MAX(as_of) FROM mart_book_trend")
    if latest is not None:
        return int(latest)
    latest = db.scalar("SELECT MAX(as_of) FROM mart_book_opinion")
    if latest is not None:
        return int(latest)
    return resolve_as_of(db, None)


async def run_explanations(
    db: OlapDatabase,
    client: Any = None,
    *,
    as_of: DateLike = None,
    limit: int | None = None,
    trend_run_id: str | None = None,
    opinion_run_id: str | None = None,
    direction_run_id: str | None = None,
    enrich: bool = False,
    generator: OllamaGenerator | None = None,
    classifier: SentimentClassifier | None = None,
    settings: ExpertSettings = DEFAULT_SETTINGS,
    write_marts: bool = True,
) -> ExplainReport:
    """Полный цикл: цели -> контекст -> факты -> карточки -> витрины."""
    detection_date = resolve_expert_as_of(db, as_of)
    trend_run_id = trend_run_id or _latest_run_id(db, "mart_book_trend")
    opinion_run_id = opinion_run_id or _latest_run_id(db, "mart_book_opinion")
    direction_run_id = direction_run_id or _latest_run_id(db, "mart_direction_trend")

    target_limit = limit if limit is not None else settings.max_books
    target_ids = select_targets(db, target_limit)
    if not target_ids:
        raise ValueError("Нет целей: сначала выполните детекцию трендов и анализ мнений")

    contexts_map = build_contexts(
        db,
        target_ids,
        as_of=detection_date,
        trend_run_id=trend_run_id,
        opinion_run_id=opinion_run_id,
        direction_run_id=direction_run_id,
        classifier=classifier,
    )
    contexts = [contexts_map[book_id] for book_id in target_ids if book_id in contexts_map]

    adaptations_by_book: dict[str, list[AdaptationInfo]] = {}
    if enrich and client is not None:
        adaptations_by_book = await _enrich_adaptations(client, contexts)

    report = explain_contexts(
        contexts,
        as_of=detection_date,
        settings=settings,
        trend_run_id=trend_run_id,
        opinion_run_id=opinion_run_id,
        adaptations_by_book=adaptations_by_book,
        generator=generator,
    )
    if write_marts:
        write_report(db, report)
    return report


async def _enrich_adaptations(
    client: Any,
    contexts: Sequence[BookContext],
) -> dict[str, list[AdaptationInfo]]:
    from src.expert.enrichment import fetch_adaptations

    qid_to_book_id: dict[str, str] = {}
    for context in contexts:
        if context.profile.wikidata_id:
            qid_to_book_id[context.profile.wikidata_id] = context.profile.book_id
    if not qid_to_book_id:
        return {}
    try:
        return await fetch_adaptations(client, qid_to_book_id)
    except Exception as error:  # noqa: BLE001 - обогащение не должно ломать прогон
        LOGGER.warning("Обогащение Wikidata пропущено: %s", error)
        return {}


def _optional_int(value: object) -> int | None:
    return int(value) if value is not None else None


def _loads_list(value: object) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(str(value))
    except (json.JSONDecodeError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []
