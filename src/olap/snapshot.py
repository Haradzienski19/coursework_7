"""Сборка снимка «Звезды» из живых источников без списков книг в коде."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from src.collectors.base import HttpClient
from src.collectors.mentions import build_index, extract_mentions
from src.collectors.models import BookMetadata, Candidate, CollectorStats, FeedItem
from src.collectors.nobel import NobelCollector, NobelLaureate
from src.collectors.openlibrary import TRENDING_PERIODS, OpenLibraryCollector
from src.collectors.rss import RssCollector
from src.collectors.ru_lists import RuListCollector
from src.collectors.wikidata import SITELINK_TYPES, WikidataCollector
from src.collectors.wikimedia import WikimediaCollector, fill_missing_days
from src.config import (
    COLLECTOR_CONCURRENCY,
    MAX_SNAPSHOT_BOOKS,
    MIN_SNAPSHOT_BOOKS,
    NOBEL_LAUREATES_PATH,
    PAGEVIEWS_DAYS,
    PAGEVIEWS_PROJECTS,
    RU_BOOK_QUOTA_SHARE,
    SCHEMA_VERSION,
    SITELINK_LANGUAGES,
    SITELINK_LIMIT,
    WIKIMEDIA_DISCOVERY_LIMIT,
)
from src.olap.db import OlapDatabase
from src.olap.etl import (
    ensure_dates,
    ensure_sources,
    fact_row,
    finish_run,
    load_books,
    load_candidates,
    load_facts,
    record_source_status,
    snapshot_summary,
    start_run,
)
from src.olap.metrics import compute_interest_metrics
from src.olap.origin import ORIGIN_RU_WORK, classify_origin
from src.olap.quality import QUALITY_OK, assess_metadata
from src.utils.paths import display_path

LOGGER = logging.getLogger(__name__)

RU_LIST_SOURCE_IDS = {
    "fantlab",
    "fantlab_popular",
    "labirint",
    "livelib",
    "labirint_new",
}

# Доля слотов снимка, зарезервированная под книги последних двух лет.
NEW_BOOK_QUOTA_SHARE = 0.2


class SnapshotError(RuntimeError):
    """Снимок не соответствует критериям готовности Этапа 1."""


@dataclass(slots=True)
class SnapshotParams:
    days: int = PAGEVIEWS_DAYS
    min_books: int = MIN_SNAPSHOT_BOOKS
    projects: tuple[str, ...] = tuple(PAGEVIEWS_PROJECTS.values())
    max_books: int = MAX_SNAPSHOT_BOOKS
    top_days: int = 1
    published_after: str = "2015-01-01"
    max_laureates: int = 120
    concurrency: int = COLLECTOR_CONCURRENCY
    sitelink_languages: tuple[str, ...] = SITELINK_LANGUAGES
    sitelink_limit: int = SITELINK_LIMIT
    ru_quota_share: float = RU_BOOK_QUOTA_SHARE
    end_date: date = field(default_factory=lambda: date.today() - timedelta(days=1))

    @property
    def start_date(self) -> date:
        return self.end_date - timedelta(days=self.days - 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "days": self.days,
            "min_books": self.min_books,
            "projects": list(self.projects),
            "max_books": self.max_books,
            "top_days": self.top_days,
            "published_after": self.published_after,
            "max_laureates": self.max_laureates,
            "sitelink_languages": list(self.sitelink_languages),
            "sitelink_limit": self.sitelink_limit,
            "new_book_quota_share": NEW_BOOK_QUOTA_SHARE,
            "ru_book_quota_share": self.ru_quota_share,
            "end_date": self.end_date.isoformat(),
        }


@dataclass(slots=True)
class DiscoveryResult:
    books: list[BookMetadata]
    candidates: list[Candidate]
    laureates: list[NobelLaureate] = field(default_factory=list)


def _candidate_from_qid(qid: str, discovery_source: str, detail: str | None) -> Candidate:
    return Candidate(
        book_id=f"wd:{qid}",
        title=qid,
        discovery_source=discovery_source,
        wikidata_id=qid,
        detail=detail,
    )


async def discover_books(
    wikidata: WikidataCollector,
    wikimedia: WikimediaCollector,
    openlibrary: OpenLibraryCollector,
    nobel: NobelCollector,
    params: SnapshotParams,
) -> DiscoveryResult:
    """Собирает кандидатов из свежих данных и оставляет только книги с sitelinks."""
    candidates: dict[str, Candidate] = {}

    def remember(items: Sequence[Candidate]) -> None:
        for candidate in items:
            candidates.setdefault(candidate.book_id, candidate)

    remember(await wikidata.recent_works(params.published_after, params.max_books * 2))

    for language in params.sitelink_languages:
        project = PAGEVIEWS_PROJECTS.get(language)
        if not project:
            continue
        for type_qid in SITELINK_TYPES:
            remember(
                await wikidata.works_with_sitelinks(
                    f"https://{project}/",
                    f"wikidata_literary_{language}",
                    type_qid,
                    params.sitelink_limit,
                )
            )
        remember(
            await wikidata.recent_works_with_sitelinks(
                f"https://{project}/",
                f"wikidata_recent_{language}",
                f"{params.end_date.year - 2}-01-01",
                params.sitelink_limit,
            )
        )
        if language == "ru":
            remember(
                await wikidata.russian_works_with_sitelinks(
                    f"https://{project}/",
                    "wikidata_russian_ru",
                    params.sitelink_limit,
                )
            )

    laureates = await nobel.laureates(params.max_laureates)
    author_qids = [laureate.wikidata_id for laureate in laureates if laureate.wikidata_id]
    if author_qids:
        remember(await wikidata.works_by_authors(author_qids, params.max_books * 2))

    top_qids: set[str] = set()
    for project in params.projects:
        for offset in range(params.top_days):
            day = params.end_date - timedelta(days=offset)
            articles = await wikimedia.top_articles(project, day, WIKIMEDIA_DISCOVERY_LIMIT)
            titles = [article.title for article in articles]
            if not titles:
                continue
            mapping = await wikimedia.resolve_titles(project, titles)
            top_qids.update(mapping.values())
    for qid in sorted(top_qids):
        candidates.setdefault(
            f"wd:{qid}",
            _candidate_from_qid(qid, "wikimedia_top", "top-articles"),
        )

    for period in TRENDING_PERIODS:
        remember(await openlibrary.trending(period))

    # Типы из Wikidata уже гарантируют литературное произведение; фильтр нужен
    # только для кандидатов, найденных по популярным статьям и премиям.
    trusted = {
        candidate.wikidata_id
        for candidate in candidates.values()
        if candidate.wikidata_id and candidate.discovery_source.startswith("wikidata_")
    }
    untrusted = [
        candidate.wikidata_id
        for candidate in candidates.values()
        if candidate.wikidata_id and candidate.wikidata_id not in trusted
    ]
    accepted = trusted | (await wikidata.filter_literary(untrusted) if untrusted else set())
    metadata = await wikidata.fetch_metadata(sorted(accepted), "wikidata_literary")

    for book in metadata:
        candidate = candidates.get(book.book_id)
        if candidate is not None:
            book.discovery_source = candidate.discovery_source

    published: list[BookMetadata] = []
    excluded_quality: list[BookMetadata] = []
    for book in metadata:
        if assess_metadata(book).status == QUALITY_OK:
            published.append(book)
        else:
            excluded_quality.append(book)
    if excluded_quality:
        LOGGER.info("Контентный фильтр исключил книг: %s", len(excluded_quality))

    with_series = [
        book for book in published if any(lang in PAGEVIEWS_PROJECTS for lang in book.sitelinks)
    ]
    # Сортировка по числу sitelinks выносит вперёд классику, поэтому часть слотов
    # резервируется под свежие книги: без них нечего классифицировать как new_wave.
    with_series.sort(
        key=lambda book: (-len(book.sitelinks), book.first_published_year or 0, book.book_id)
    )
    selected = select_books(
        with_series, params.max_books, params.end_date, ru_quota_share=params.ru_quota_share
    )
    LOGGER.info(
        "Обнаружено кандидатов: %s, литературных книг: %s, с sitelinks: %s, отобрано: %s",
        len(candidates),
        len(metadata),
        len(with_series),
        len(selected),
    )
    return DiscoveryResult(
        books=selected, candidates=list(candidates.values()), laureates=laureates
    )


def select_books(
    books: Sequence[BookMetadata],
    max_books: int,
    end_date: date,
    new_quota_share: float = NEW_BOOK_QUOTA_SHARE,
    ru_quota_share: float = RU_BOOK_QUOTA_SHARE,
) -> list[BookMetadata]:
    """Отбирает книги под три управляемые квоты.

    Сначала резервируется доля под русскоязычные произведения (``ru_quota_share``),
    затем под издания последних двух лет, остальные слоты заполняются по числу
    sitelinks. Квоты не урезают общий размер: недоиспользованная доля возвращается
    в общий пул.
    """
    ru_limit = max(1, int(max_books * ru_quota_share))
    fresh_limit = max(1, int(max_books * new_quota_share))
    fresh_threshold = end_date.year - 2
    selected: list[BookMetadata] = []
    seen: set[str] = set()

    def take(book: BookMetadata) -> None:
        selected.append(book)
        seen.add(book.book_id)

    for book in books:
        if len(selected) >= ru_limit:
            break
        if book.book_id not in seen and classify_origin(book.original_language) == ORIGIN_RU_WORK:
            take(book)

    fresh_selected = 0
    for book in books:
        if fresh_selected >= fresh_limit or len(selected) >= max_books:
            break
        year = book.first_published_year
        if book.book_id not in seen and year is not None and year >= fresh_threshold:
            take(book)
            fresh_selected += 1

    for book in books:
        if len(selected) >= max_books:
            break
        if book.book_id not in seen:
            take(book)
    return selected


async def collect_pageview_facts(
    books: Sequence[BookMetadata],
    wikimedia: WikimediaCollector,
    params: SnapshotParams,
) -> list[dict[str, Any]]:
    """Запрашивает дневные ряды только для обнаруженных книг и заполняет нули."""
    semaphore = asyncio.Semaphore(max(1, params.concurrency))
    project_by_language = {
        language: project
        for language, project in PAGEVIEWS_PROJECTS.items()
        if project in params.projects
    }

    async def fetch(
        book: BookMetadata, language: str, project: str, title: str
    ) -> list[dict[str, Any]]:
        async with semaphore:
            points = await wikimedia.article_series(
                project, title, params.start_date, params.end_date
            )
        return [
            fact_row(point.date_id, book.book_id, f"wikimedia_{language}", point.views)
            for point in fill_missing_days(points, params.start_date, params.end_date)
        ]

    tasks = [
        fetch(book, language, project, title)
        for book in books
        for language, title in book.sitelinks.items()
        if (project := project_by_language.get(language)) is not None and title
    ]
    if not tasks:
        return []

    results = await asyncio.gather(*tasks)
    rows: list[dict[str, Any]] = []
    for chunk in results:
        rows.extend(chunk)
    return rows


async def collect_mention_facts(
    books: Sequence[BookMetadata],
    rss: RssCollector,
    ru_lists: RuListCollector,
    params: SnapshotParams,
) -> list[dict[str, Any]]:
    """Считает упоминания книг в RSS и русскоязычных списках."""
    items: list[FeedItem] = []
    for result in await rss.fetch_all():
        items.extend(result.items)
    items.extend(await ru_lists.fetch_all())
    if not items:
        return []

    index = build_index([(book.book_id, book.title) for book in books])
    records = extract_mentions(items, index, fallback_date=params.end_date)
    start_id = int(params.start_date.strftime("%Y%m%d"))
    end_id = int(params.end_date.strftime("%Y%m%d"))
    rss_feed_names = set(rss.feeds)

    aggregated: Counter[tuple[int, str, str]] = Counter()
    for record in records:
        source_id = "rss" if record.origin in rss_feed_names else record.origin
        if source_id not in RU_LIST_SOURCE_IDS and source_id != "rss":
            continue
        date_id = min(max(record.date_id, start_id), end_id)
        aggregated[(date_id, record.book_id, source_id)] += record.mentions

    return [
        fact_row(date_id, book_id, source_id, mentions_count=mentions)
        for (date_id, book_id, source_id), mentions in sorted(aggregated.items())
    ]


def _source_stats(
    wikimedia: WikimediaCollector,
    wikidata: WikidataCollector,
    openlibrary: OpenLibraryCollector,
    nobel: NobelCollector,
    rss: RssCollector,
    ru_lists: RuListCollector,
) -> list[CollectorStats]:
    return [
        wikimedia.stats,
        wikidata.stats,
        openlibrary.stats,
        nobel.stats,
        rss.stats,
        ru_lists.stats,
    ]


def _write_laureates(laureates: Sequence[NobelLaureate], path: str | Path | None) -> None:
    """Сохраняет лауреатов Нобелевской премии для контекста карточек (офлайн)."""
    if path is None or not laureates:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "name": laureate.name,
            "year": laureate.year,
            "motivation": laureate.motivation,
            "wikidata_id": laureate.wikidata_id,
            "country": laureate.country,
        }
        for laureate in laureates
    ]
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


async def build_snapshot(
    client: HttpClient,
    db: OlapDatabase,
    params: SnapshotParams | None = None,
    export_path: str | Path | None = None,
    manifest_path: str | Path | None = None,
    laureates_path: str | Path | None = NOBEL_LAUREATES_PATH,
) -> dict[str, Any]:
    """Полный цикл: discovery -> ряды -> загрузка «Звезды» -> манифест."""
    settings = params or SnapshotParams()
    db.initialize()
    run_id = start_run(db, settings.to_dict())

    wikimedia = WikimediaCollector(client)
    wikidata = WikidataCollector(client)
    openlibrary = OpenLibraryCollector(client)
    nobel = NobelCollector(client)
    rss = RssCollector(client)
    ru_lists = RuListCollector(client)

    stats = _source_stats(wikimedia, wikidata, openlibrary, nobel, rss, ru_lists)
    try:
        discovery = await discover_books(wikidata, wikimedia, openlibrary, nobel, settings)
        if not discovery.books:
            raise SnapshotError("Ни один источник не дал книг с sitelinks")

        pageview_rows = await collect_pageview_facts(discovery.books, wikimedia, settings)
        if not pageview_rows:
            raise SnapshotError("Pageviews не вернули ни одной точки ряда")

        mention_rows = await collect_mention_facts(discovery.books, rss, ru_lists, settings)

        ensure_sources(db)
        ensure_dates(db, settings.start_date, settings.end_date)
        load_candidates(
            db,
            [
                {
                    "book_id": candidate.book_id,
                    "title": candidate.title,
                    "author_name": candidate.author_name,
                    "discovery_source": candidate.discovery_source,
                    "discovery_detail": candidate.detail,
                    "score": candidate.score,
                }
                for candidate in discovery.candidates
            ],
        )
        load_books(db, discovery.books)
        load_facts(db, [*pageview_rows, *mention_rows])
        compute_interest_metrics(db)

        summary = snapshot_summary(db)
        if summary["books_with_series"] < settings.min_books:
            raise SnapshotError(
                "Книг с рядом активности меньше порога: "
                f"{summary['books_with_series']} < {settings.min_books}"
            )

        record_source_status(db, run_id, stats)
        finish_run(
            db,
            run_id,
            "ok",
            books_loaded=summary["books"],
            fact_rows=summary["fact_rows"],
        )
        _write_laureates(discovery.laureates, laureates_path)
        origin_counts: Counter[str] = Counter(
            classify_origin(book.original_language, "ru" in book.sitelinks, book.discovery_source)
            for book in discovery.books
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "built_at": datetime.now().isoformat(timespec="seconds"),
            "params": settings.to_dict(),
            "summary": summary,
            "origin": dict(origin_counts),
            "discovery_sources": dict(
                Counter(candidate.discovery_source for candidate in discovery.candidates)
            ),
            "book_discovery_sources": dict(
                Counter(book.discovery_source for book in discovery.books)
            ),
            "sources": [
                {
                    "source_id": item.source_id,
                    "status": item.status,
                    "requests": item.requests,
                    "errors": item.errors,
                    "message": item.message,
                }
                for item in stats
            ],
            "export_path": display_path(export_path) if export_path else None,
            "export_path_relative": export_path is not None,
        }
        if manifest_path is not None:
            target = Path(manifest_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        if export_path is not None:
            db.export_snapshot(export_path)
        return manifest
    except Exception as error:
        record_source_status(db, run_id, stats)
        finish_run(db, run_id, "failed", books_loaded=0, fact_rows=0, notes=str(error))
        raise
