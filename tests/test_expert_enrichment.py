import json

import pytest

from src.collectors.base import FetchResult
from src.expert.enrichment import adaptation_query, fetch_adaptations


class _FakeClient:
    def __init__(self, body: str, status: int = 200) -> None:
        self.body = body
        self.status = status
        self.calls = 0

    async def post_text(
        self,
        url: str,
        data: str | bytes | None = None,
        json_body: object | None = None,
        **kwargs: object,
    ) -> FetchResult:
        self.calls += 1
        return FetchResult(url=url, text=self.body, status=self.status, from_cache=False)


def _payload() -> str:
    return json.dumps(
        {
            "results": {
                "bindings": [
                    {
                        "book": {"value": "http://www.wikidata.org/entity/Q1"},
                        "film": {"value": "http://www.wikidata.org/entity/Q2"},
                        "filmLabel": {"value": "Экранизация"},
                        "date": {"value": "2005-01-01T00:00:00Z"},
                    },
                    {
                        "book": {"value": "http://www.wikidata.org/entity/Q1"},
                        "film": {"value": "http://www.wikidata.org/entity/Q3"},
                        "filmLabel": {"value": "Сериал"},
                    },
                ]
            }
        }
    )


def test_adaptation_query_uses_p144() -> None:
    query = adaptation_query(["Q1"])
    assert "wdt:P144" in query
    assert "wd:Q1" in query


@pytest.mark.asyncio
async def test_fetch_adaptations_parses_films() -> None:
    client = _FakeClient(_payload())
    result = await fetch_adaptations(client, {"Q1": "wd:Q1"})

    assert client.calls == 1
    films = result["wd:Q1"]
    assert {film.film_qid for film in films} == {"Q2", "Q3"}
    by_qid = {film.film_qid: film for film in films}
    assert by_qid["Q2"].year == 2005
    assert by_qid["Q2"].film_label == "Экранизация"


@pytest.mark.asyncio
async def test_fetch_adaptations_skips_unknown_book_and_failures() -> None:
    client = _FakeClient(_payload())
    assert await fetch_adaptations(client, {"Q99": "wd:Q99"}) == {}

    failing = _FakeClient("", status=0)
    assert await fetch_adaptations(failing, {"Q1": "wd:Q1"}) == {}


@pytest.mark.asyncio
async def test_fetch_adaptations_handles_bad_json() -> None:
    client = _FakeClient("{not json")
    assert await fetch_adaptations(client, {"Q1": "wd:Q1"}) == {}
