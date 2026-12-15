import pytest

from src.collectors.mentions import (
    MentionIndex,
    build_index,
    extract_mentions,
    parse_published,
)
from src.collectors.models import FeedItem
from src.collectors.ru_lists import ListSource, RuListCollector, parse_book_links
from tests.conftest import FakeHttpClient

LIST_HTML = """
<html><body>
  <a href="/work123">Дюна</a>
  <a href="/work456">Солярис</a>
  <a href="/work789">Подробнее</a>
  <a href="/author/1">Фрэнк Герберт</a>
  <a href="/work123">Дюна</a>
</body></html>
"""


def test_parse_book_links_filters_generic_and_duplicates() -> None:
    source = ListSource(name="fantlab", url="https://fantlab.ru/rating", link_pattern=r"/work\d+")
    items = parse_book_links(LIST_HTML, source.url, source)
    assert [item.title for item in items] == ["Дюна", "Солярис"]
    assert items[0].link == "https://fantlab.ru/work123"
    assert items[0].feed == "fantlab"


@pytest.mark.asyncio
async def test_ru_list_collector(fake_client: FakeHttpClient) -> None:
    source = ListSource(name="fantlab", url="https://fantlab.ru/rating", link_pattern=r"/work\d+")
    fake_client.pages[source.url] = LIST_HTML
    collector = RuListCollector(fake_client, sources={"fantlab": source})  # type: ignore[arg-type]

    items = await collector.fetch_all()

    assert len(items) == 2
    assert collector.stats.status == "ok"


@pytest.mark.asyncio
async def test_ru_list_collector_degrades() -> None:
    collector = RuListCollector(FakeHttpClient(default_status=500))  # type: ignore[arg-type]
    assert await collector.fetch_all() == []
    assert collector.stats.status == "degraded"


def test_build_index_and_find() -> None:
    index = build_index([("wd:Q1", "Дюна"), ("wd:Q2", "Солярис")])
    assert isinstance(index, MentionIndex)
    assert index.find("Сегодня обсуждают роман ДЮНА и Солярис") == ["wd:Q1", "wd:Q2"]


def test_index_does_not_match_substrings() -> None:
    index = build_index([("wd:Q1", "Дюна")])
    assert index.find("Дюнария — это другое слово") == []
    assert index.find("дюна") == ["wd:Q1"]


def test_short_titles_are_ignored() -> None:
    index = build_index([("wd:Q1", "Оно"), ("wd:Q2", "Дюна")])
    assert index.find("Оно и Дюна") == ["wd:Q2"]


def test_parse_published_formats() -> None:
    assert parse_published("Mon, 01 Jan 2024 10:00:00 GMT") == 20240101
    assert parse_published("2024-02-03T12:00:00Z") == 20240203
    assert parse_published(None, fallback=None) > 0
    assert parse_published("not a date", fallback=None) > 0


def test_extract_mentions_counts_per_day_and_feed() -> None:
    index = build_index([("wd:Q1", "Дюна")])
    items = [
        FeedItem(
            feed="Горький",
            title="Дюна снова в топе",
            link="https://gorky.media/1",
            published="Mon, 01 Jan 2024 10:00:00 GMT",
        ),
        FeedItem(
            feed="Горький",
            title="Дюна и кино",
            link="https://gorky.media/2",
            published="Mon, 01 Jan 2024 12:00:00 GMT",
        ),
        FeedItem(
            feed="Полка",
            title="Дюна: обзор",
            link="https://polka.academy/1",
            published="Tue, 02 Jan 2024 10:00:00 GMT",
        ),
    ]
    records = extract_mentions(items, index)
    assert [
        (record.book_id, record.date_id, record.mentions, record.origin) for record in records
    ] == [
        ("wd:Q1", 20240101, 2, "Горький"),
        ("wd:Q1", 20240102, 1, "Полка"),
    ]
