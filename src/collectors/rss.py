"""RSS-ленты экспертных литературных изданий."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import feedparser

from src.collectors.base import HttpClient
from src.collectors.models import CollectorStats, FeedItem
from src.config import RSS_FEEDS
from src.nlp.text_clean import strip_html

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FeedFetch:
    feed: str
    url: str
    items: list[FeedItem]
    ok: bool
    message: str | None = None


def parse_feed(payload: str, feed_name: str) -> list[FeedItem]:
    """Разбирает RSS/Atom через feedparser."""
    parsed = feedparser.parse(payload)
    items: list[FeedItem] = []
    for entry in parsed.entries:
        title = strip_html(str(entry.get("title") or "")).strip()
        if not title:
            continue
        items.append(
            FeedItem(
                feed=feed_name,
                title=title,
                link=str(entry.get("link") or ""),
                summary=strip_html(str(entry.get("summary") or ""))[:1000],
                published=str(entry.get("published") or entry.get("updated") or "") or None,
            )
        )
    return items


class RssCollector:
    """Загружает настроенные RSS-ленты и не падает при сбое одной из них."""

    def __init__(
        self,
        client: HttpClient,
        feeds: dict[str, str] | None = None,
        source_id: str = "rss",
    ) -> None:
        self.client = client
        self.feeds = dict(feeds or RSS_FEEDS)
        self.stats = CollectorStats(source_id=source_id)

    async def fetch_feed(self, name: str, url: str) -> FeedFetch:
        self.stats.record_request()
        response = await self.client.get_text(url)
        if not response.ok:
            message = f"{name}: статус {response.status}"
            self.stats.record_error(message)
            return FeedFetch(feed=name, url=url, items=[], ok=False, message=message)
        try:
            items = parse_feed(response.text, name)
        except (ValueError, TypeError) as error:
            message = f"{name}: {error}"
            self.stats.record_error(message)
            return FeedFetch(feed=name, url=url, items=[], ok=False, message=message)
        return FeedFetch(feed=name, url=url, items=items, ok=True)

    async def fetch_all(self) -> list[FeedFetch]:
        results: list[FeedFetch] = []
        for name, url in self.feeds.items():
            results.append(await self.fetch_feed(name, url))
        return results


def dump_feeds(items: list[FeedItem]) -> str:
    """Сериализует записи лент для кэша."""
    return json.dumps(
        [
            {
                "feed": item.feed,
                "title": item.title,
                "link": item.link,
                "summary": item.summary,
                "published": item.published,
            }
            for item in items
        ],
        ensure_ascii=False,
        indent=2,
    )
