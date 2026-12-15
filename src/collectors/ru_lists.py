"""Русскоязычные списки книг: Фантлаб, Лабиринт, LiveLib."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from src.collectors.base import HttpClient
from src.collectors.models import CollectorStats, FeedItem

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ListSource:
    name: str
    url: str
    link_pattern: str


RU_LIST_SOURCES: dict[str, ListSource] = {
    "fantlab": ListSource(
        name="fantlab",
        url="https://fantlab.ru/rating/work/best",
        link_pattern=r"/work\d+",
    ),
    "labirint": ListSource(
        name="labirint",
        url="https://www.labirint.ru/best/",
        link_pattern=r"/books/\d+",
    ),
    "livelib": ListSource(
        name="livelib",
        url="https://www.livelib.ru/books/bestsellers",
        link_pattern=r"/book/\d+",
    ),
    "fantlab_popular": ListSource(
        name="fantlab_popular",
        url="https://fantlab.ru/rating/work/popular",
        link_pattern=r"/work\d+",
    ),
    "labirint_new": ListSource(
        name="labirint_new",
        url="https://www.labirint.ru/new/",
        link_pattern=r"/books/\d+",
    ),
}

GENERIC_TITLES = {
    "подробнее",
    "читать",
    "купить",
    "отзывы",
    "все книги",
    "далее",
    "next",
    "more",
}


def parse_book_links(html: str, base_url: str, source: ListSource) -> list[FeedItem]:
    """Извлекает названия книг из списка по шаблону ссылки."""
    if not html:
        return []
    soup = BeautifulSoup(html, "html.parser")
    pattern = re.compile(source.link_pattern)
    seen: set[str] = set()
    items: list[FeedItem] = []
    for anchor in soup.find_all("a", href=pattern):
        title = " ".join(anchor.get_text(" ", strip=True).split())
        href = anchor.get("href") or ""
        if len(title) < 3 or title.lower() in GENERIC_TITLES:
            continue
        key = title.lower()
        if key in seen:
            continue
        seen.add(key)
        items.append(
            FeedItem(
                feed=source.name,
                title=title,
                link=urljoin(base_url, href),
            )
        )
    return items


class RuListCollector:
    """Загружает публичные списки и превращает их в упоминания книг."""

    def __init__(
        self,
        client: HttpClient,
        sources: dict[str, ListSource] | None = None,
        source_id: str = "ru_lists",
    ) -> None:
        self.client = client
        self.sources = dict(sources or RU_LIST_SOURCES)
        self.stats = CollectorStats(source_id=source_id)

    async def fetch_source(self, source: ListSource) -> list[FeedItem]:
        self.stats.record_request()
        response = await self.client.get_text(source.url)
        if not response.ok:
            self.stats.record_error(f"{source.name}: статус {response.status}")
            return []
        try:
            return parse_book_links(response.text, source.url, source)
        except (ValueError, TypeError) as error:
            self.stats.record_error(f"{source.name}: {error}")
            return []

    async def fetch_all(self) -> list[FeedItem]:
        collected: list[FeedItem] = []
        for source in self.sources.values():
            collected.extend(await self.fetch_source(source))
        return collected
