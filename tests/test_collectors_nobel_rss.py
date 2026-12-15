import json

import pytest

from src.collectors.nobel import NobelCollector, is_literature_prize, parse_laureates
from src.collectors.rss import RssCollector, parse_feed
from src.config import NOBEL_API_URL
from tests.conftest import FakeHttpClient

NOBEL_PAYLOAD = json.dumps(
    {
        "laureates": [
            {
                "id": "1024",
                "knownName": {"en": "Jon Fosse"},
                "wikidata": {"id": "Q1892"},
                "birth": {"place": {"country": {"en": "Norway"}}},
                "nobelPrizes": [
                    {
                        "awardYear": "2023",
                        "category": {"en": "Literature"},
                        "motivation": {"en": "for innovative plays and prose"},
                    }
                ],
            },
            {
                "id": "2000",
                "knownName": {"en": "Physics Person"},
                "nobelPrizes": [
                    {
                        "awardYear": "2023",
                        "category": {"en": "Physics"},
                        "motivation": {"en": "for physics"},
                    }
                ],
            },
        ]
    }
)

RSS_XML = """<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0">
  <channel>
    <title>Горький</title>
    <item>
      <title>Новый роман и «Дюна»</title>
      <link>https://gorky.media/novel</link>
      <description>Обзор книги Дюна и других новинок.</description>
      <pubDate>Mon, 01 Jan 2024 10:00:00 GMT</pubDate>
    </item>
    <item>
      <title>Без даты</title>
      <link>https://gorky.media/other</link>
      <description>Короткая заметка.</description>
    </item>
  </channel>
</rss>
"""


def test_is_literature_prize() -> None:
    assert is_literature_prize({"category": {"en": "Literature"}})
    assert not is_literature_prize({"category": {"en": "Physics"}})


def test_parse_laureates_filters_category() -> None:
    laureates = parse_laureates(NOBEL_PAYLOAD)
    assert len(laureates) == 1
    assert laureates[0].name == "Jon Fosse"
    assert laureates[0].year == 2023
    assert laureates[0].wikidata_id == "Q1892"
    assert laureates[0].country == "Norway"


@pytest.mark.asyncio
async def test_nobel_collector(fake_client: FakeHttpClient) -> None:
    url = f"{NOBEL_API_URL}/laureates?limit=200&nobelPrizeCategory=lit&format=json"
    fake_client.pages[url] = NOBEL_PAYLOAD
    collector = NobelCollector(fake_client)  # type: ignore[arg-type]

    laureates = await collector.laureates()

    assert len(laureates) == 1
    assert collector.stats.status == "ok"


@pytest.mark.asyncio
async def test_nobel_collector_degrades() -> None:
    collector = NobelCollector(FakeHttpClient(default_status=500))  # type: ignore[arg-type]
    assert await collector.laureates() == []
    assert collector.stats.status == "degraded"


def test_parse_feed() -> None:
    items = parse_feed(RSS_XML, "Горький")
    assert len(items) == 2
    assert items[0].title == "Новый роман и «Дюна»"
    assert items[0].feed == "Горький"
    assert items[0].published is not None
    assert "Дюна" in items[0].summary


@pytest.mark.asyncio
async def test_rss_collector_returns_all_feeds(fake_client: FakeHttpClient) -> None:
    collector = RssCollector(
        fake_client,  # type: ignore[arg-type]
        feeds={"Горький": "https://gorky.media/feed/", "Полка": "https://polka.academy/rss.xml"},
    )
    fake_client.pages["https://gorky.media/feed/"] = RSS_XML

    results = await collector.fetch_all()

    assert [result.ok for result in results] == [True, False]
    assert collector.stats.status == "degraded"
    assert len(results[0].items) == 2
