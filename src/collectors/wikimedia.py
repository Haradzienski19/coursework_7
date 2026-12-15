"""Wikimedia Pageviews и сопоставление статей с элементами Wikidata."""

from __future__ import annotations

import json
import logging
from datetime import date, timedelta
from urllib.parse import quote, urlencode

from src.collectors.base import HttpClient
from src.collectors.models import CollectorStats, PageviewPoint, TopArticle
from src.config import (
    MEDIAWIKI_API_URL,
    WIKIDATA_USER_AGENT,
    WIKIMEDIA_PAGEVIEWS_URL,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_ACCESS = "all-access"
DEFAULT_AGENT = "user"
PAGEVIEWS_GRANULARITY = "daily"
MAX_TITLES_PER_QUERY = 50
WIKIMEDIA_HEADERS = {"User-Agent": WIKIDATA_USER_AGENT}


def format_day(value: date) -> str:
    return value.strftime("%Y%m%d")


def normalize_article(title: str) -> str:
    """Приводит заголовок статьи к виду, который принимает API."""
    return quote(title.replace(" ", "_"), safe="()_,'-")


def build_article_url(
    project: str,
    article: str,
    start: date,
    end: date,
    access: str = DEFAULT_ACCESS,
    agent: str = DEFAULT_AGENT,
) -> str:
    return (
        f"{WIKIMEDIA_PAGEVIEWS_URL}/per-article/{project}/{access}/{agent}/"
        f"{normalize_article(article)}/{PAGEVIEWS_GRANULARITY}/"
        f"{format_day(start)}/{format_day(end)}"
    )


def build_top_url(project: str, day: date, access: str = DEFAULT_ACCESS) -> str:
    return (
        f"{WIKIMEDIA_PAGEVIEWS_URL}/top/{project}/{access}/{day.year}/{day.month:02d}/{day.day:02d}"
    )


def build_pageprops_url(project: str, titles: list[str]) -> str:
    query = urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": "2",
            "prop": "pageprops",
            "ppprop": "wikibase_item",
            "redirects": "1",
            "titles": "|".join(titles),
        }
    )
    return MEDIAWIKI_API_URL.format(project=project) + "?" + query


def parse_article_series(payload: str | dict) -> list[PageviewPoint]:
    """Разбирает ответ per-article: timestamp 2024010100 -> 20240101."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    items = data.get("items") or []
    points: list[PageviewPoint] = []
    for item in items:
        timestamp = str(item.get("timestamp", ""))
        if len(timestamp) < 8 or not timestamp[:8].isdigit():
            continue
        points.append(
            PageviewPoint(
                date_id=int(timestamp[:8]),
                views=int(item.get("views", 0)),
            )
        )
    return sorted(points, key=lambda point: point.date_id)


def parse_top_articles(payload: str | dict, project: str, limit: int = 1000) -> list[TopArticle]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    items = data.get("items") or []
    if not items:
        return []
    articles = items[0].get("articles") or []
    return [
        TopArticle(
            project=project,
            title=str(article.get("article", "")),
            views=int(article.get("views", 0)),
            rank=int(article.get("rank", index + 1)),
        )
        for index, article in enumerate(articles[:limit])
        if article.get("article")
    ]


def parse_pageprops(payload: str | dict) -> dict[str, str]:
    """Возвращает соответствие «заголовок статьи -> QID»."""
    data = json.loads(payload) if isinstance(payload, str) else payload
    pages = (data.get("query") or {}).get("pages") or {}
    mapping: dict[str, str] = {}
    iterable = pages if isinstance(pages, list) else pages.values()
    for page in iterable:
        qid = (page.get("pageprops") or {}).get("wikibase_item")
        title = page.get("title")
        if qid and title:
            mapping[title] = qid
    return mapping


def fill_missing_days(
    points: list[PageviewPoint],
    start: date,
    end: date,
) -> list[PageviewPoint]:
    """Дополняет ряд нулями, чтобы он был непрерывным."""
    existing = {point.date_id: point.views for point in points}
    result: list[PageviewPoint] = []
    current = start
    while current <= end:
        date_id = int(current.strftime("%Y%m%d"))
        result.append(PageviewPoint(date_id=date_id, views=existing.get(date_id, 0)))
        current += timedelta(days=1)
    return result


class WikimediaCollector:
    """Дневные просмотры статей и топы проектов Викимедиа."""

    def __init__(self, client: HttpClient, source_id: str = "wikimedia") -> None:
        self.client = client
        self.stats = CollectorStats(source_id=source_id)

    async def article_series(
        self,
        project: str,
        article: str,
        start: date,
        end: date,
    ) -> list[PageviewPoint]:
        url = build_article_url(project, article, start, end)
        self.stats.record_request()
        result = await self.client.get_text(url, headers=WIKIMEDIA_HEADERS)
        if result.status == 404:
            # Статья существует, но данных за период нет — это не сбой.
            return []
        if not result.ok:
            self.stats.record_error(f"{project}/{article}: статус {result.status}")
            return []
        try:
            return parse_article_series(result.text)
        except (json.JSONDecodeError, ValueError) as error:
            self.stats.record_error(f"{project}/{article}: {error}")
            return []

    async def top_articles(
        self,
        project: str,
        day: date,
        limit: int = 1000,
    ) -> list[TopArticle]:
        url = build_top_url(project, day)
        self.stats.record_request()
        result = await self.client.get_text(url, headers=WIKIMEDIA_HEADERS)
        if not result.ok:
            self.stats.record_error(f"top {project} {day}: статус {result.status}")
            return []
        try:
            return parse_top_articles(result.text, project, limit=limit)
        except (json.JSONDecodeError, ValueError) as error:
            self.stats.record_error(f"top {project} {day}: {error}")
            return []

    async def resolve_titles(self, project: str, titles: list[str]) -> dict[str, str]:
        """Сопоставляет заголовки статей с QID через pageprops."""
        mapping: dict[str, str] = {}
        for start in range(0, len(titles), MAX_TITLES_PER_QUERY):
            batch = titles[start : start + MAX_TITLES_PER_QUERY]
            url = build_pageprops_url(project, batch)
            self.stats.record_request()
            result = await self.client.get_text(url, headers=WIKIMEDIA_HEADERS)
            if not result.ok:
                self.stats.record_error(f"pageprops {project}: статус {result.status}")
                continue
            try:
                mapping.update(parse_pageprops(result.text))
            except (json.JSONDecodeError, ValueError) as error:
                self.stats.record_error(f"pageprops {project}: {error}")
        return mapping
