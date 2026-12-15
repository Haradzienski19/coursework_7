import json

import pytest

from src.collectors.wikidata import (
    WikidataCollector,
    literary_filter_query,
    metadata_query,
    parse_candidates,
    parse_metadata,
    parse_qid_list,
    parse_search_entity,
    parse_year,
    plausible_year,
    qid_from_uri,
    recent_works_with_sitelinks_query,
    sitelink_title,
    works_with_sitelinks_query,
)
from src.config import WIKIDATA_ENDPOINT
from tests.conftest import FakeHttpClient

METADATA_PAYLOAD = {
    "results": {
        "bindings": [
            {
                "work": {"value": "http://www.wikidata.org/entity/Q190192"},
                "workLabel": {"value": "Дюна"},
                "author": {"value": "http://www.wikidata.org/entity/Q443"},
                "authorLabel": {"value": "Фрэнк Герберт"},
                "countryLabel": {"value": "США"},
                "date": {"value": "1965-08-01T00:00:00Z"},
                "genreLabel": {"value": "научная фантастика"},
                "awardLabel": {"value": "премия Хьюго"},
                "languageLabel": {"value": "английский"},
                "ruTitle": {"value": "Дюна (роман)"},
                "enTitle": {"value": "Dune (novel)"},
            },
            {
                "work": {"value": "http://www.wikidata.org/entity/Q190192"},
                "workLabel": {"value": "Дюна"},
                "genreLabel": {"value": "роман"},
            },
            {
                "work": {"value": "http://www.wikidata.org/entity/Q999"},
                "workLabel": {"value": "Сборник"},
                "genreLabel": {"value": "поэзия"},
                "date": {"value": "2020-01-01T00:00:00Z"},
            },
        ]
    }
}

CANDIDATE_PAYLOAD = {
    "results": {
        "bindings": [
            {
                "work": {"value": "http://www.wikidata.org/entity/Q190192"},
                "workLabel": {"value": "Дюна"},
                "date": {"value": "1965-08-01T00:00:00Z"},
            }
        ]
    }
}


def test_qid_and_year_parsing() -> None:
    assert qid_from_uri("http://www.wikidata.org/entity/Q42") == "Q42"
    assert qid_from_uri(None) is None
    assert parse_year("1965-08-01T00:00:00Z") == 1965
    assert parse_year("-0500-01-01T00:00:00Z") == 500
    assert parse_year("") is None


def test_sitelink_title_converts_article_url() -> None:
    assert (
        sitelink_title(
            "https://ru.wikipedia.org/wiki/%D0%94%D1%8E%D0%BD%D0%B0_(%D1%80%D0%BE%D0%BC%D0%B0%D0%BD)"
        )
        == "Дюна (роман)"
    )
    assert sitelink_title("Dune_(novel)") == "Dune (novel)"
    assert sitelink_title(None) is None


def test_parse_metadata_merges_rows() -> None:
    books = parse_metadata(METADATA_PAYLOAD, "wikidata_recent")
    by_id = {book.book_id: book for book in books}
    dune = by_id["wd:Q190192"]

    assert dune.title == "Дюна"
    assert dune.author_id == "wd:Q443"
    assert dune.author_name == "Фрэнк Герберт"
    assert dune.author_country == "США"
    assert dune.first_published_year == 1965
    assert dune.original_language == "английский"
    assert set(dune.genres) == {"научная фантастика", "роман"}
    assert dune.form == "проза"
    assert dune.awards == ("премия Хьюго",)
    assert dune.sitelinks["ru"] == "Дюна (роман)"
    assert dune.wikipedia_url_ru == "https://ru.wikipedia.org/wiki/Дюна_(роман)"
    assert by_id["wd:Q999"].form == "поэзия"


def test_parse_metadata_falls_back_to_inception() -> None:
    payload = {
        "results": {
            "bindings": [
                {
                    "work": {"value": "http://www.wikidata.org/entity/Q35160"},
                    "workLabel": {"value": "Одиссея"},
                    "inception": {"value": "-0800-01-01T00:00:00Z"},
                }
            ]
        }
    }
    book = parse_metadata(payload, "wikidata_literary_ru")[0]
    assert book.first_published_year == 800


def test_parse_metadata_uses_earliest_known_year() -> None:
    payload = {
        "results": {
            "bindings": [
                {
                    "work": {"value": "http://www.wikidata.org/entity/Q42"},
                    "inception": {"value": "1900-01-01T00:00:00Z"},
                },
                {
                    "work": {"value": "http://www.wikidata.org/entity/Q42"},
                    "date": {"value": "1950-01-01T00:00:00Z"},
                },
            ]
        }
    }
    book = parse_metadata(payload, "wikidata_literary_ru")[0]
    assert book.first_published_year == 1900


def test_parse_candidates_deduplicates() -> None:
    candidates = parse_candidates(CANDIDATE_PAYLOAD, "wikidata_recent")
    assert len(candidates) == 1
    assert candidates[0].book_id == "wd:Q190192"
    assert candidates[0].year == 1965


def test_query_builders_include_qids() -> None:
    assert "wd:Q42" in metadata_query(["Q42"])
    assert "wd:Q42" in literary_filter_query(["Q42"])
    assert "wd:Q7725634" in literary_filter_query(["Q42"])


def test_works_with_sitelinks_query() -> None:
    query = works_with_sitelinks_query("https://ru.wikipedia.org/", "Q47461344", 150)
    assert "wd:Q47461344" in query
    assert "https://ru.wikipedia.org/" in query
    assert "schema:isPartOf" in query
    assert "LIMIT 150" in query


def test_recent_works_with_sitelinks_query_filters_by_date() -> None:
    query = recent_works_with_sitelinks_query("https://en.wikipedia.org/", "2020-01-01", 120)
    assert "wdt:P577" in query
    assert "2020-01-01" in query
    assert "https://en.wikipedia.org/" in query
    assert "LIMIT 120" in query


def test_plausible_year_drops_future_dates() -> None:
    assert plausible_year(1999) == 1999
    assert plausible_year(2781) is None
    assert plausible_year(None) is None


def test_parse_qid_list() -> None:
    payload = {
        "results": {
            "bindings": [
                {"work": {"value": "http://www.wikidata.org/entity/Q1"}},
                {"work": {"value": "http://www.wikidata.org/entity/Q2"}},
            ]
        }
    }
    assert parse_qid_list(payload) == {"Q1", "Q2"}


def test_parse_search_entity() -> None:
    assert parse_search_entity({"search": [{"id": "Q42"}]}) == "Q42"
    assert parse_search_entity({"search": []}) is None


@pytest.mark.asyncio
async def test_collector_fetches_metadata(fake_client: FakeHttpClient) -> None:
    fake_client.posts[WIKIDATA_ENDPOINT] = json.dumps(METADATA_PAYLOAD)
    collector = WikidataCollector(fake_client)  # type: ignore[arg-type]

    books = await collector.fetch_metadata(["Q190192", "Q999"], "wikidata_recent")

    assert {book.book_id for book in books} == {"wd:Q190192", "wd:Q999"}
    assert collector.stats.requests == 1
    assert collector.stats.status == "ok"
    assert "query=" in fake_client.post_requests[0][1]


@pytest.mark.asyncio
async def test_collector_marks_degraded_on_error() -> None:
    client = FakeHttpClient(default_status=503)
    collector = WikidataCollector(client)  # type: ignore[arg-type]

    assert await collector.fetch_metadata(["Q1"], "test") == []
    assert collector.stats.status == "degraded"


@pytest.mark.asyncio
async def test_collector_works_with_sitelinks(fake_client: FakeHttpClient) -> None:
    payload = {
        "results": {"bindings": [{"work": {"value": "http://www.wikidata.org/entity/Q190192"}}]}
    }
    fake_client.posts[WIKIDATA_ENDPOINT] = json.dumps(payload)
    collector = WikidataCollector(fake_client)  # type: ignore[arg-type]

    candidates = await collector.works_with_sitelinks(
        "https://ru.wikipedia.org/", "wikidata_literary_ru", "Q7725634", 100
    )

    assert [candidate.book_id for candidate in candidates] == ["wd:Q190192"]
    assert candidates[0].discovery_source == "wikidata_literary_ru"
    assert "Q7725634" in fake_client.post_requests[0][1]
    assert collector.stats.status == "ok"
