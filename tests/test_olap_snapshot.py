import json
from datetime import date
from urllib.parse import unquote, unquote_plus

import pytest

from src.collectors.base import FetchResult
from src.collectors.models import BookMetadata, Candidate, PageviewPoint, TopArticle
from src.olap.db import OlapDatabase
from src.olap.snapshot import (
    SnapshotParams,
    build_snapshot,
    collect_pageview_facts,
    discover_books,
    select_books,
)

WIKIDATA = "https://query.wikidata.org/sparql"


def _book(
    book_id: str,
    title: str,
    sitelinks: dict[str, str],
    discovery_source: str = "wikidata_literary",
    year: int = 1965,
) -> BookMetadata:
    return BookMetadata(
        book_id=book_id,
        title=title,
        discovery_source=discovery_source,
        author_id="wd:Q443",
        author_name="Фрэнк Герберт",
        author_country="США",
        first_published_year=year,
        wikidata_id=book_id.replace("wd:", ""),
        genres=("роман",),
        sitelinks=sitelinks,
    )


class StubWikidata:
    def __init__(self, recent, laureate_works, accepted, metadata):
        self.recent = recent
        self.laureate_works = laureate_works
        self.accepted = accepted
        self.metadata = metadata
        self.seen = []

    async def recent_works(self, published_after, limit):
        return self.recent

    async def works_with_sitelinks(self, project_domain, discovery_source, type_qid, limit=400):
        return []

    async def recent_works_with_sitelinks(
        self, project_domain, discovery_source, since="2015-01-01", limit=400
    ):
        return []

    async def russian_works_with_sitelinks(self, project_domain, discovery_source, limit=400):
        return []

    async def works_by_authors(self, author_qids, limit):
        return self.laureate_works

    async def filter_literary(self, qids):
        self.seen = list(qids)
        return self.accepted

    async def fetch_metadata(self, qids, discovery_source):
        return [self.metadata[qid] for qid in qids if qid in self.metadata]


class StubWikimedia:
    def __init__(self, top, mapping):
        self.top = top
        self.mapping = mapping
        self.series_requests = []

    async def top_articles(self, project, day, limit=1000):
        return [TopArticle(project=project, title=title, views=1000, rank=1) for title in self.top]

    async def resolve_titles(self, project, titles):
        return {title: qid for title, qid in self.mapping.items() if title in titles}

    async def article_series(self, project, article, start, end):
        self.series_requests.append((project, article))
        return [PageviewPoint(date_id=20240102, views=5)]


class StubOpenLibrary:
    async def trending(self, period):
        return []


class StubNobel:
    async def laureates(self, limit=200):
        class Laureate:
            wikidata_id = "Q443"

        return [Laureate()]


@pytest.mark.asyncio
async def test_discovery_uses_only_source_results() -> None:
    wikidata = StubWikidata(
        recent=[Candidate("wd:Q1", "Дюна", "wikidata_recent", wikidata_id="Q1")],
        laureate_works=[Candidate("wd:Q2", "Солярис", "nobel", wikidata_id="Q2")],
        accepted={"Q1", "Q2"},
        metadata={
            "Q1": _book("wd:Q1", "Дюна", {"ru": "Дюна (роман)", "en": "Dune (novel)"}),
            "Q2": _book("wd:Q2", "Солярис", {"en": "Solaris (novel)"}),
        },
    )
    wikimedia = StubWikimedia(top=["Посторонняя статья"], mapping={"Посторонняя статья": "Q3"})
    params = SnapshotParams(days=3, max_books=10, top_days=1, end_date=date(2024, 1, 3))

    result = await discover_books(wikidata, wikimedia, StubOpenLibrary(), StubNobel(), params)

    assert {book.book_id for book in result.books} == {"wd:Q1", "wd:Q2"}
    assert "wd:Q404" not in {book.book_id for book in result.books}
    sources = {book.book_id: book.discovery_source for book in result.books}
    assert sources["wd:Q1"] == "wikidata_recent"
    assert sources["wd:Q2"] == "nobel"
    assert "Q3" in wikidata.seen


@pytest.mark.asyncio
async def test_discovery_returns_empty_without_sources() -> None:
    wikidata = StubWikidata([], [], set(), {})
    result = await discover_books(
        wikidata,
        StubWikimedia([], {}),
        StubOpenLibrary(),
        StubNobel(),
        SnapshotParams(days=3, end_date=date(2024, 1, 3)),
    )
    assert result.books == []
    assert result.candidates == []


def test_select_books_reserves_slots_for_fresh_titles() -> None:
    end = date(2024, 1, 3)
    classics = [
        _book(f"wd:Q{i}", f"Классика {i}", {"ru": "x", "en": "y"}, year=1900) for i in range(10)
    ]
    fresh = [
        _book("wd:Q100", "Новинка", {"ru": "x"}, year=2023),
        _book("wd:Q101", "Ещё новинка", {"ru": "x"}, year=2024),
    ]
    selected = select_books([*classics, *fresh], max_books=10, end_date=end)
    ids = [book.book_id for book in selected]

    assert len(ids) == 10
    assert ids[0] == "wd:Q100"
    assert ids[1] == "wd:Q101"
    assert len(set(ids)) == 10


def test_select_books_fills_rest_with_best_sitelinks() -> None:
    end = date(2024, 1, 3)
    books = [
        _book("wd:Q1", "Первая", {"ru": "a", "en": "b", "de": "c"}),
        _book("wd:Q2", "Вторая", {"ru": "a", "en": "b"}),
    ]
    selected = select_books(books, max_books=2, end_date=end)
    assert [book.book_id for book in selected] == ["wd:Q1", "wd:Q2"]


@pytest.mark.asyncio
async def test_collect_pageview_facts_fills_calendar() -> None:
    wikimedia = StubWikimedia([], {})
    params = SnapshotParams(
        days=3,
        projects=("ru.wikipedia.org", "en.wikipedia.org"),
        end_date=date(2024, 1, 3),
    )
    books = [_book("wd:Q1", "Дюна", {"ru": "Дюна", "en": "Dune", "ja": "デュナ"})]

    rows = await collect_pageview_facts(books, wikimedia, params)

    # ja не входит в проекты снимка, поэтому запросов только два.
    assert len(rows) == 2 * 3
    assert {row["source_id"] for row in rows} == {"wikimedia_ru", "wikimedia_en"}
    assert {row["date_id"] for row in rows} == {20240101, 20240102, 20240103}
    values = [row["views_count"] for row in rows if row["source_id"] == "wikimedia_ru"]
    assert values == [0, 5, 0]


class RoutedClient:
    """Маршрутизирует запросы по URL и телу SPARQL, как настоящие API."""

    def __init__(self) -> None:
        self.get_urls: list[str] = []
        self.post_bodies: list[str] = []

    def _result(self, url: str, body: str | None) -> FetchResult:
        if body is None:
            return FetchResult(url=url, text="", status=404, from_cache=False)
        return FetchResult(url=url, text=body, status=200, from_cache=False)

    async def get_text(self, url: str, **kwargs: object) -> FetchResult:
        self.get_urls.append(url)
        if "/metrics/pageviews/per-article/" in url:
            payload = {
                "items": [
                    {"timestamp": "2024010100", "views": 10},
                    {"timestamp": "2024010200", "views": 20},
                    {"timestamp": "2024010300", "views": 30},
                ]
            }
            return self._result(url, json.dumps(payload))
        if "/metrics/pageviews/top/" in url:
            payload = {"items": [{"articles": [{"article": "Дюна", "views": 500, "rank": 1}]}]}
            return self._result(url, json.dumps(payload))
        if "pageprops" in url:
            payload = {
                "query": {"pages": [{"title": "Дюна", "pageprops": {"wikibase_item": "Q1"}}]}
            }
            return self._result(url, json.dumps(payload))
        if "openlibrary.org/trending" in url:
            return self._result(url, json.dumps({"works": []}))
        if "api.nobelprize.org" in url:
            return self._result(url, json.dumps({"laureates": []}))
        if "gorky.media" in url or "polka.academy" in url or "arzamas.academy" in url:
            return self._result(url, "<rss><channel></channel></rss>")
        if "fantlab.ru" in url or "labirint.ru" in url or "livelib.ru" in url:
            return self._result(url, "<html><body></body></html>")
        return self._result(url, None)

    async def post_text(
        self, url: str, data: str | bytes | None = None, **kwargs: object
    ) -> FetchResult:
        body = data.decode("utf-8") if isinstance(data, bytes) else str(data or "")
        self.post_bodies.append(body)
        decoded = unquote_plus(body)
        if "wdt:P31 wd:Q571" in decoded and "wdt:P577" in decoded:
            payload = {
                "results": {
                    "bindings": [
                        {
                            "work": {"value": "http://www.wikidata.org/entity/Q1"},
                            "workLabel": {"value": "Дюна"},
                            "date": {"value": "1965-08-01T00:00:00Z"},
                        }
                    ]
                }
            }
            return self._result(url, json.dumps(payload))
        if "wdt:P279* wd:Q7725634" in decoded:
            payload = {
                "results": {"bindings": [{"work": {"value": "http://www.wikidata.org/entity/Q1"}}]}
            }
            return self._result(url, json.dumps(payload))
        if "schema:isPartOf" in decoded and "wdt:P50" not in decoded:
            payload = {
                "results": {
                    "bindings": [
                        {
                            "work": {"value": "http://www.wikidata.org/entity/Q1"},
                            "workLabel": {"value": "Дюна"},
                            "date": {"value": "1965-08-01T00:00:00Z"},
                        }
                    ]
                }
            }
            return self._result(url, json.dumps(payload))
        if "?workLabel" in decoded:
            payload = {
                "results": {
                    "bindings": [
                        {
                            "work": {"value": "http://www.wikidata.org/entity/Q1"},
                            "workLabel": {"value": "Дюна"},
                            "author": {"value": "http://www.wikidata.org/entity/Q443"},
                            "authorLabel": {"value": "Фрэнк Герберт"},
                            "countryLabel": {"value": "США"},
                            "date": {"value": "1965-08-01T00:00:00Z"},
                            "genreLabel": {"value": "роман"},
                            "ruTitle": {"value": "Дюна (роман)"},
                            "enTitle": {"value": "Dune (novel)"},
                        }
                    ]
                }
            }
            return self._result(url, json.dumps(payload))
        return self._result(url, json.dumps({"results": {"bindings": []}}))


@pytest.mark.asyncio
async def test_build_snapshot_end_to_end_uses_discovered_books_only() -> None:
    client = RoutedClient()
    db = OlapDatabase(":memory:")
    params = SnapshotParams(
        days=3,
        min_books=1,
        max_books=10,
        top_days=1,
        projects=("ru.wikipedia.org", "en.wikipedia.org"),
        end_date=date(2024, 1, 3),
    )
    try:
        manifest = await build_snapshot(client, db, params)
        assert manifest["summary"]["books_with_series"] == 1
        assert manifest["summary"]["fact_rows"] == 6
        assert db.scalar("SELECT COUNT(*) FROM dim_book") == 1
        assert db.scalar("SELECT title FROM dim_book") == "Дюна"
        assert db.scalar("SELECT COUNT(*) FROM dim_book WHERE book_id = 'wd:Q404'") == 0
        assert db.scalar("SELECT COUNT(*) FROM fact_interest_daily WHERE views_count > 0") == 6
        assert any("Дюна" in unquote(url) for url in client.get_urls if "per-article" in url)
        assert any("wdt:P31 wd:Q571" in unquote_plus(body) for body in client.post_bodies)
    finally:
        db.close()
