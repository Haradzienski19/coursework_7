import json

import pytest

from src.collectors.openlibrary import (
    OpenLibraryCollector,
    candidate_from_search,
    metadata_from_candidate,
    parse_search_docs,
    parse_trending,
)
from src.config import OPENLIBRARY_BASE_URL
from tests.conftest import FakeHttpClient

TRENDING_PAYLOAD = json.dumps(
    {
        "works": [
            {
                "key": "/works/OL123W",
                "title": "Dune",
                "author_name": ["Frank Herbert"],
                "first_publish_year": 1965,
                "edition_count": 42,
            },
            {
                "key": "/works/OL456W",
                "title": "Без года",
            },
            {"key": "/works/OL789W"},
        ]
    }
)

SEARCH_PAYLOAD = json.dumps(
    {
        "docs": [
            {
                "key": "/works/OL999W",
                "title": "Дюна",
                "author_name": ["Фрэнк Герберт"],
                "first_publish_year": 1965,
            }
        ]
    }
)


def test_parse_trending_skips_untitled() -> None:
    candidates = parse_trending(TRENDING_PAYLOAD, "daily")
    assert [candidate.book_id for candidate in candidates] == ["ol:OL123W", "ol:OL456W"]
    assert candidates[0].author_name == "Frank Herbert"
    assert candidates[0].year == 1965
    assert candidates[0].discovery_source == "openlibrary_daily"


def test_metadata_from_candidate_uses_trending_payload() -> None:
    candidate = parse_trending(TRENDING_PAYLOAD, "weekly")[0]
    metadata = metadata_from_candidate(candidate, TRENDING_PAYLOAD)
    assert metadata.book_id == "ol:OL123W"
    assert metadata.first_published_year == 1965
    assert metadata.author_name == "Frank Herbert"


def test_metadata_from_candidate_without_payload() -> None:
    candidate = parse_trending(TRENDING_PAYLOAD, "daily")[0]
    metadata = metadata_from_candidate(candidate)
    assert metadata.openlibrary_id == "OL123W"
    assert metadata.form == "проза"


def test_parse_search_docs_and_candidate() -> None:
    docs = parse_search_docs(SEARCH_PAYLOAD)
    assert len(docs) == 1
    candidate = candidate_from_search(docs[0], "openlibrary_search")
    assert candidate is not None
    assert candidate.book_id == "ol:OL999W"
    assert candidate.title == "Дюна"


@pytest.mark.asyncio
async def test_collector_trending(fake_client: FakeHttpClient) -> None:
    fake_client.pages[f"{OPENLIBRARY_BASE_URL}/trending/daily.json"] = TRENDING_PAYLOAD
    collector = OpenLibraryCollector(fake_client)  # type: ignore[arg-type]

    candidates = await collector.trending("daily")

    assert len(candidates) == 2
    assert collector.stats.status == "ok"


@pytest.mark.asyncio
async def test_collector_degrades_on_error() -> None:
    collector = OpenLibraryCollector(FakeHttpClient(default_status=500))  # type: ignore[arg-type]
    assert await collector.trending("daily") == []
    assert collector.stats.status == "degraded"
