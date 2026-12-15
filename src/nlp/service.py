"""Оркестрация мнений читателей: цели трендов -> сбор отзывов -> витрины."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.collectors.secondary_search import fantlab, goodreads, labirint
from src.collectors.secondary_search.parsing import TextFetcher
from src.config import (
    OPINION_MAX_BOOKS,
    OPINION_MIN_REVIEWS,
    OPINION_N_TOPICS,
    OPINION_REVIEWS_PER_SOURCE,
    OPINION_SOURCES,
    OPINION_USE_TRANSFORMER,
)
from src.nlp.opinions import BookOpinion, ReviewItem, analyze_reviews
from src.nlp.sentiment import SentimentClassifier
from src.olap.db import OlapDatabase
from src.olap.queries import DateLike
from src.trends.features import resolve_as_of

LOGGER = logging.getLogger(__name__)

SCRAPERS = {
    "fantlab": fantlab.scrape_fantlab,
    "labirint": labirint.scrape_labirint,
    "goodreads": goodreads.scrape_goodreads,
}
SOURCE_LABELS = {"fantlab": "Fantlab", "labirint": "Labirint", "goodreads": "Goodreads"}


@dataclass(frozen=True, slots=True)
class OpinionTarget:
    """Книга, для которой собираются мнения читателей."""

    book_id: str
    title: str
    author: str | None
    stream: str | None


@dataclass(frozen=True, slots=True)
class OpinionReport:
    """Результат одного прогона анализа мнений."""

    run_id: str
    as_of: int
    trend_run_id: str | None
    targets: tuple[OpinionTarget, ...]
    opinions: tuple[BookOpinion, ...]
    reviews_stored: int
    degraded_sources: tuple[str, ...]
    sentiment_source: str
    sources: tuple[str, ...]
    stats: dict[str, Any]

    def to_dict(self, top: int | None = None) -> dict[str, Any]:
        opinions = self.opinions if top is None else self.opinions[:top]
        return {
            "run_id": self.run_id,
            "as_of": self.as_of,
            "trend_run_id": self.trend_run_id,
            "sentiment_source": self.sentiment_source,
            "sources": list(self.sources),
            "degraded_sources": list(self.degraded_sources),
            "stats": self.stats,
            "books": [opinion.as_dict() for opinion in opinions],
        }


def _new_run_id() -> str:
    return f"opinion:{datetime.now().strftime('%Y%m%dT%H%M%S')}:{uuid.uuid4().hex[:6]}"


def load_targets(db: OlapDatabase, limit: int | None = None) -> list[OpinionTarget]:
    """Отбирает книги-тренды последнего прогона и нобелевские кейсы."""
    trend_rows = db.query(
        """
        SELECT m.book_id, b.title, a.name AS author, m.stream
        FROM mart_book_trend AS m
        JOIN dim_book AS b ON b.book_id = m.book_id
        LEFT JOIN dim_author AS a ON a.author_id = b.author_id
        WHERE m.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        ORDER BY m.rank
        """
    )
    nobel_rows = db.query(
        """
        SELECT b.book_id, b.title, a.name AS author
        FROM dim_book AS b
        LEFT JOIN dim_author AS a ON a.author_id = b.author_id
        WHERE b.discovery_source = 'nobel'
          AND b.book_id NOT IN (
              SELECT book_id FROM mart_book_trend
              WHERE run_id = (SELECT MAX(run_id) FROM mart_book_trend)
          )
        ORDER BY b.book_id
        """
    )

    targets: list[OpinionTarget] = []
    seen: set[str] = set()
    for row in trend_rows:
        book_id = str(row["book_id"])
        targets.append(OpinionTarget(book_id, str(row["title"]), row["author"], row["stream"]))
        seen.add(book_id)
    for row in nobel_rows:
        book_id = str(row["book_id"])
        if book_id in seen:
            continue
        targets.append(OpinionTarget(book_id, str(row["title"]), row["author"], None))
        seen.add(book_id)

    if limit is not None and limit > 0:
        targets = targets[:limit]
    return targets


def _build_query(target: OpinionTarget) -> str:
    if target.author:
        return f"{target.title} {target.author}"
    return target.title


async def collect_reviews(
    client: TextFetcher,
    targets: Sequence[OpinionTarget],
    sources: Sequence[str] = OPINION_SOURCES,
    max_reviews_per_source: int = OPINION_REVIEWS_PER_SOURCE,
) -> tuple[dict[str, list[ReviewItem]], tuple[str, ...]]:
    """Собирает отзывы по книгам, помечая деградировавшие источники."""
    reviews_by_book: dict[str, list[ReviewItem]] = {}
    degraded: set[str] = set()

    for target in targets:
        query = _build_query(target)
        items: list[ReviewItem] = []
        for name in sources:
            scraper = SCRAPERS.get(name)
            if scraper is None:
                continue
            try:
                result = await scraper(client, query, max_reviews=max_reviews_per_source)
            except Exception as error:  # noqa: BLE001 - источник не должен ломать прогон
                LOGGER.warning("Источник %s недоступен для %r: %s", name, query, error)
                degraded.add(name)
                continue
            if result is None:
                continue
            if result.degraded:
                degraded.add(name)
            label = SOURCE_LABELS.get(name, name)
            for text in result.reviews:
                items.append(ReviewItem(source_id=label, source_url=result.url, text=text))
        reviews_by_book[target.book_id] = items

    return reviews_by_book, tuple(sorted(degraded))


def _resolve_as_of(db: OlapDatabase, as_of: DateLike) -> int:
    if as_of is not None:
        return resolve_as_of(db, as_of)
    latest = db.scalar("SELECT MAX(as_of) FROM mart_book_trend")
    if latest is not None:
        return int(latest)
    return resolve_as_of(db, None)


def _opinion_row(run_id: str, as_of: int, opinion: BookOpinion) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "as_of": as_of,
        "book_id": opinion.book_id,
        "stream": opinion.stream,
        "reviews_total": opinion.reviews_total,
        "positive": opinion.counts["positive"],
        "neutral": opinion.counts["neutral"],
        "negative": opinion.counts["negative"],
        "positive_share": float(opinion.shares["positive"]),
        "neutral_share": float(opinion.shares["neutral"]),
        "negative_share": float(opinion.shares["negative"]),
        "sentiment_source": opinion.sentiment_source,
        "themes_pos_json": json.dumps(opinion.themes_positive, ensure_ascii=False),
        "themes_neg_json": json.dumps(opinion.themes_negative, ensure_ascii=False),
        "topics_json": json.dumps(opinion.topics_as_dict(), ensure_ascii=False),
        "theme_summary": opinion.theme_summary,
        "sources_json": json.dumps(list(opinion.sources), ensure_ascii=False),
        "coverage_note": opinion.coverage_note,
    }


def analyze_opinions(
    db: OlapDatabase,
    targets: Sequence[OpinionTarget],
    reviews_by_book: dict[str, list[ReviewItem]],
    degraded_sources: Sequence[str] = (),
    *,
    as_of: DateLike = None,
    run_id: str | None = None,
    trend_run_id: str | None = None,
    classifier: SentimentClassifier | None = None,
    n_topics: int = OPINION_N_TOPICS,
    min_reviews: int = OPINION_MIN_REVIEWS,
    sources: Sequence[str] = OPINION_SOURCES,
    write_marts: bool = True,
) -> OpinionReport:
    """Агрегирует собранные отзывы и (опционально) пишет витрины мнений."""
    detection_date = _resolve_as_of(db, as_of)
    if trend_run_id is None:
        trend_run_id = db.scalar("SELECT MAX(run_id) FROM mart_book_trend")
    engine = classifier or SentimentClassifier(use_transformer=OPINION_USE_TRANSFORMER)

    opinions = [
        analyze_reviews(
            target.book_id,
            target.stream,
            reviews_by_book.get(target.book_id, []),
            engine,
            n_topics=n_topics,
            min_reviews=min_reviews,
        )
        for target in targets
    ]

    reviews_stored = sum(len(reviews_by_book.get(target.book_id, [])) for target in targets)
    books_with_reviews = sum(1 for opinion in opinions if opinion.reviews_total > 0)
    streams: dict[str, int] = {}
    for opinion in opinions:
        if opinion.stream:
            streams[opinion.stream] = streams.get(opinion.stream, 0) + 1

    stats: dict[str, Any] = {
        "books_targeted": len(opinions),
        "books_with_reviews": books_with_reviews,
        "reviews_stored": reviews_stored,
        "streams": streams,
        "degraded_sources": list(degraded_sources),
        "sentiment_source": engine.last_source,
    }
    LOGGER.info(
        "Мнения на %s: книг %s, с отзывами %s, отзывов %s, деградировали %s",
        detection_date,
        len(opinions),
        books_with_reviews,
        reviews_stored,
        stats["degraded_sources"],
    )

    report = OpinionReport(
        run_id=run_id or _new_run_id(),
        as_of=detection_date,
        trend_run_id=trend_run_id,
        targets=tuple(targets),
        opinions=tuple(opinions),
        reviews_stored=reviews_stored,
        degraded_sources=tuple(degraded_sources),
        sentiment_source=engine.last_source,
        sources=tuple(sources),
        stats=stats,
    )
    if write_marts:
        write_report(db, report, reviews_by_book)
    return report


def write_report(
    db: OlapDatabase,
    report: OpinionReport,
    reviews_by_book: dict[str, list[ReviewItem]] | None = None,
) -> None:
    """Заменяет витрины прогона (идемпотентно по ``run_id``)."""
    db.execute("DELETE FROM mart_book_opinion WHERE run_id = ?", [report.run_id])

    db.insert_rows(
        "opinion_run",
        [
            {
                "run_id": report.run_id,
                "as_of": report.as_of,
                "trend_run_id": report.trend_run_id,
                "sources": json.dumps(list(report.sources)),
                "books_targeted": len(report.opinions),
                "books_with_reviews": report.stats["books_with_reviews"],
                "reviews_stored": report.reviews_stored,
                "degraded": len(report.degraded_sources),
                "sentiment_source": report.sentiment_source,
                "status": "ok",
                "notes": None,
            }
        ],
        key_columns=["run_id"],
    )
    db.insert_rows(
        "mart_book_opinion",
        [_opinion_row(report.run_id, report.as_of, opinion) for opinion in report.opinions],
        key_columns=["run_id", "book_id"],
    )

    if reviews_by_book:
        unique_reviews: dict[tuple[str, str, str], dict[str, Any]] = {}
        for opinion in report.opinions:
            for review in reviews_by_book.get(opinion.book_id, []):
                key = (opinion.book_id, review.source_id, review.text_hash)
                unique_reviews[key] = {
                    "book_id": opinion.book_id,
                    "source_id": review.source_id,
                    "source_url": review.source_url,
                    "language": review.language,
                    "text_hash": review.text_hash,
                    "review_text": review.text,
                }
        db.insert_rows(
            "review_raw",
            list(unique_reviews.values()),
            key_columns=["book_id", "source_id", "text_hash"],
        )

    _update_fact_shares(db, report)


def _update_fact_shares(db: OlapDatabase, report: OpinionReport) -> None:
    """Проставляет дневные доли тональности на дату прогона там, где есть отзывы."""
    for opinion in report.opinions:
        if opinion.reviews_total == 0:
            continue
        db.execute(
            "UPDATE fact_interest_daily SET sentiment_pos_share = ?, sentiment_neg_share = ? "
            "WHERE book_id = ? AND date_id = ?",
            [
                opinion.shares["positive"] / 100.0,
                opinion.shares["negative"] / 100.0,
                opinion.book_id,
                report.as_of,
            ],
        )


async def run_opinions(
    db: OlapDatabase,
    client: TextFetcher,
    *,
    sources: Sequence[str] = OPINION_SOURCES,
    limit: int | None = OPINION_MAX_BOOKS,
    max_reviews: int = OPINION_REVIEWS_PER_SOURCE,
    min_reviews: int = OPINION_MIN_REVIEWS,
    n_topics: int = OPINION_N_TOPICS,
    as_of: DateLike = None,
    run_id: str | None = None,
    trend_run_id: str | None = None,
    classifier: SentimentClassifier | None = None,
    write_marts: bool = True,
) -> OpinionReport:
    """Полный цикл: цели трендов -> сбор отзывов -> анализ и витрины."""
    targets = load_targets(db, limit=limit)
    reviews_by_book, degraded = await collect_reviews(
        client, targets, sources, max_reviews_per_source=max_reviews
    )
    return analyze_opinions(
        db,
        targets,
        reviews_by_book,
        degraded,
        as_of=as_of,
        run_id=run_id,
        trend_run_id=trend_run_id,
        classifier=classifier,
        n_topics=n_topics,
        min_reviews=min_reviews,
        sources=sources,
        write_marts=write_marts,
    )
