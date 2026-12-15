"""Точечный живой поиск отзывов по одному названию (без записи в снимок)."""

from __future__ import annotations

import logging
from typing import Any

from src.api.config import ApiSettings
from src.collectors.secondary_search.parsing import TextFetcher
from src.config import OPINION_N_TOPICS, OPINION_SOURCES, OPINION_USE_TRANSFORMER
from src.nlp.opinions import ReviewItem, analyze_reviews
from src.nlp.sentiment import SentimentClassifier, polarity_counts, polarity_shares
from src.nlp.service import OpinionTarget, collect_reviews
from src.utils.urls import normalize_url

LOGGER = logging.getLogger(__name__)

LIVE_NOTE = (
    "Живой запрос к открытым источникам по одному названию. Результат не записывается "
    "в снимок; недоступный источник помечается degraded и не ломает ответ."
)


def _source_breakdown(
    reviews: list[ReviewItem],
    engine: SentimentClassifier,
) -> list[dict[str, Any]]:
    grouped: dict[str, list[ReviewItem]] = {}
    for review in reviews:
        grouped.setdefault(review.source_id, []).append(review)

    results: list[dict[str, Any]] = []
    for site, site_reviews in sorted(grouped.items()):
        shares = polarity_shares(
            polarity_counts(engine.classify([item.text for item in site_reviews]))
        )
        results.append(
            {
                "site": site,
                "url": normalize_url(
                    next((item.source_url for item in site_reviews if item.source_url), None)
                ),
                "review_count": len(site_reviews),
                "positive_share": float(shares["positive"]),
                "neutral_share": float(shares["neutral"]),
                "negative_share": float(shares["negative"]),
                "theme_summary": None,
                "degraded": False,
            }
        )
    return results


async def run_live_search(
    client: TextFetcher,
    title: str,
    author: str | None,
    settings: ApiSettings,
) -> dict[str, Any]:
    """Собирает и агрегирует отзывы по одному названию из открытых источников."""
    target = OpinionTarget(book_id="live", title=title, author=author, stream=None)
    reviews_by_book, degraded = await collect_reviews(
        client,
        [target],
        sources=OPINION_SOURCES,
        max_reviews_per_source=settings.live_max_reviews,
    )
    reviews = reviews_by_book.get("live", [])
    engine = SentimentClassifier(use_transformer=OPINION_USE_TRANSFORMER)
    opinion = analyze_reviews(
        "live",
        None,
        reviews,
        engine,
        n_topics=OPINION_N_TOPICS,
    )

    sources = _source_breakdown(reviews, engine)
    for item in sources:
        if item["site"] in {_label(name) for name in degraded}:
            item["degraded"] = True

    overall = {
        "reviews_total": opinion.reviews_total,
        "positive_share": float(opinion.shares["positive"]),
        "neutral_share": float(opinion.shares["neutral"]),
        "negative_share": float(opinion.shares["negative"]),
        "theme_summary": opinion.theme_summary,
        "sentiment_source": opinion.sentiment_source,
        "coverage_note": opinion.coverage_note,
    }
    return {
        "query": f"{title} {author}".strip() if author else title,
        "mode": "live",
        "sources": sources,
        "overall": overall,
        "themes_positive": opinion.themes_positive,
        "themes_negative": opinion.themes_negative,
        "degraded": list(degraded),
        "note": LIVE_NOTE,
    }


def _label(source: str) -> str:
    from src.nlp.service import SOURCE_LABELS

    return SOURCE_LABELS.get(source, source)
