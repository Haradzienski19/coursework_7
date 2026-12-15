import json
from datetime import date

import pytest

from src.collectors.models import PageviewPoint
from src.collectors.wikimedia import (
    WikimediaCollector,
    build_article_url,
    build_top_url,
    fill_missing_days,
    normalize_article,
    parse_article_series,
    parse_pageprops,
    parse_top_articles,
)
from tests.conftest import FakeHttpClient

ARTICLE_PAYLOAD = json.dumps(
    {
        "items": [
            {"timestamp": "2024010200", "views": 20},
            {"timestamp": "2024010100", "views": 10},
        ]
    }
)

TOP_PAYLOAD = json.dumps(
    {
        "items": [
            {
                "project": "ru.wikipedia",
                "articles": [
                    {"article": "Дюна", "views": 500, "rank": 1},
                    {"article": "Заглавная страница", "views": 400, "rank": 2},
                ],
            }
        ]
    }
)

PAGEPROPS_PAYLOAD = json.dumps(
    {
        "query": {
            "pages": [
                {"title": "Дюна", "pageprops": {"wikibase_item": "Q190192"}},
                {"title": "Без элемента", "pageprops": {}},
            ]
        }
    }
)


def test_normalize_article_encodes_spaces() -> None:
    assert normalize_article("Dune Messiah") == "Dune_Messiah"


def test_build_urls_contain_period_and_project() -> None:
    url = build_article_url("ru.wikipedia.org", "Дюна", date(2024, 1, 1), date(2024, 1, 3))
    assert "per-article/ru.wikipedia.org/all-access/user/" in url
    assert url.endswith("/daily/20240101/20240103")

    top = build_top_url("en.wikipedia.org", date(2024, 1, 2))
    assert top.endswith("/top/en.wikipedia.org/all-access/2024/01/02")


def test_parse_article_series_sorts_dates() -> None:
    points = parse_article_series(ARTICLE_PAYLOAD)
    assert points == [
        PageviewPoint(date_id=20240101, views=10),
        PageviewPoint(date_id=20240102, views=20),
    ]


def test_parse_article_series_ignores_bad_timestamps() -> None:
    payload = json.dumps(
        {"items": [{"timestamp": "bad", "views": 1}, {"timestamp": "2024010100", "views": 2}]}
    )
    assert parse_article_series(payload) == [PageviewPoint(date_id=20240101, views=2)]


def test_parse_top_articles_respects_limit() -> None:
    articles = parse_top_articles(TOP_PAYLOAD, "ru.wikipedia.org", limit=1)
    assert len(articles) == 1
    assert articles[0].title == "Дюна"
    assert articles[0].views == 500


def test_parse_pageprops() -> None:
    assert parse_pageprops(PAGEPROPS_PAYLOAD) == {"Дюна": "Q190192"}


def test_fill_missing_days_adds_zeros() -> None:
    points = [PageviewPoint(date_id=20240102, views=5)]
    filled = fill_missing_days(points, date(2024, 1, 1), date(2024, 1, 3))
    assert [point.views for point in filled] == [0, 5, 0]
    assert [point.date_id for point in filled] == [20240101, 20240102, 20240103]


@pytest.mark.asyncio
async def test_collector_returns_series(fake_client: FakeHttpClient) -> None:
    url = build_article_url("ru.wikipedia.org", "Дюна", date(2024, 1, 1), date(2024, 1, 2))
    fake_client.pages[url] = ARTICLE_PAYLOAD
    collector = WikimediaCollector(fake_client)  # type: ignore[arg-type]

    points = await collector.article_series(
        "ru.wikipedia.org", "Дюна", date(2024, 1, 1), date(2024, 1, 2)
    )

    assert [point.views for point in points] == [10, 20]
    assert collector.stats.requests == 1
    assert collector.stats.status == "ok"


@pytest.mark.asyncio
async def test_collector_treats_404_as_empty_not_error(fake_client: FakeHttpClient) -> None:
    collector = WikimediaCollector(fake_client)  # type: ignore[arg-type]
    points = await collector.article_series(
        "ru.wikipedia.org", "Нет статьи", date(2024, 1, 1), date(2024, 1, 2)
    )
    assert points == []
    assert collector.stats.status == "ok"
    assert collector.stats.errors == 0


@pytest.mark.asyncio
async def test_collector_marks_degraded_on_server_error() -> None:
    client = FakeHttpClient(default_status=500)
    collector = WikimediaCollector(client)  # type: ignore[arg-type]

    points = await collector.article_series(
        "ru.wikipedia.org", "Дюна", date(2024, 1, 1), date(2024, 1, 2)
    )

    assert points == []
    assert collector.stats.status == "degraded"
    assert collector.stats.errors == 1


@pytest.mark.asyncio
async def test_collector_resolves_titles(fake_client: FakeHttpClient) -> None:
    from src.collectors.wikimedia import build_pageprops_url

    fake_client.pages[build_pageprops_url("ru.wikipedia.org", ["Дюна"])] = PAGEPROPS_PAYLOAD
    collector = WikimediaCollector(fake_client)  # type: ignore[arg-type]

    mapping = await collector.resolve_titles("ru.wikipedia.org", ["Дюна"])

    assert mapping == {"Дюна": "Q190192"}
