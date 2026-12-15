from collections.abc import Iterator

import pytest

from src.collectors.secondary_search import fantlab
from src.nlp import service
from src.olap.db import OlapDatabase

AS_OF = 20241231
BOOK_ID = "wd:b1"
TITLE = "Тестовая книга"

POSITIVE_RU = (
    "Книга отлично и прекрасно написана, сюжет захватывающе увлекает, персонажи яркие, "
    "стиль замечательно выстроен и очень понравилось читателю."
)
NEGATIVE_RU = (
    "Разочарование: сюжет скучный, герои плоские, стиль слабый, "
    "концовка слита, читать было откровенно нудно и неинтересно."
)
NEUTRAL_RU = (
    "Обычная книга, прочитал и прочитал, ничего особенного о ней сказать не могу, "
    "сюжет как сюжет, герои как герои, средний уровень."
)


def _seed(db: OlapDatabase) -> None:
    db.insert_rows(
        "dim_date",
        [
            {
                "date_id": AS_OF,
                "full_date": "2024-12-31",
                "year": 2024,
                "quarter": 4,
                "month": 12,
                "iso_week": 1,
                "day_of_week": 2,
            }
        ],
        key_columns=["date_id"],
    )
    db.insert_rows(
        "dim_book",
        [
            {
                "book_id": BOOK_ID,
                "title": TITLE,
                "first_published_year": 1950,
                "year_basis": "publication",
                "age_category": "classic",
                "discovery_source": "wikidata_literary_ru",
            }
        ],
        key_columns=["book_id"],
    )
    db.insert_rows(
        "dim_source",
        [
            {
                "source_id": "wikimedia_ru",
                "name": "Wikimedia Pageviews RU",
                "contour": "RU",
                "metric_type": "pageviews",
                "base_url": "https://ru.wikipedia.org",
                "language": "ru",
            }
        ],
        key_columns=["source_id"],
    )
    db.insert_rows(
        "fact_interest_daily",
        [
            {
                "date_id": AS_OF,
                "book_id": BOOK_ID,
                "source_id": "wikimedia_ru",
                "views_count": 100,
                "z_score_30": 2.0,
                "accel_7_30": 0.5,
            }
        ],
        key_columns=["date_id", "book_id", "source_id"],
    )
    db.insert_rows(
        "mart_book_trend",
        [
            {
                "run_id": "trend:run-1",
                "as_of": AS_OF,
                "book_id": BOOK_ID,
                "stream": "second_wave",
                "score": 3.0,
                "rank": 1,
            }
        ],
        key_columns=["run_id", "book_id"],
    )


@pytest.fixture()
def opinion_db() -> Iterator[OlapDatabase]:
    db = OlapDatabase(":memory:")
    db.initialize()
    _seed(db)
    try:
        yield db
    finally:
        db.close()


def _fantlab_pages(query: str, reviews: list[str]) -> dict[str, str]:
    search_url = fantlab.build_search_urls(query)[0]
    work_url = "https://fantlab.ru/work123"
    blocks = "".join(f"<div class='response'>{text}</div>" for text in reviews)
    return {search_url: '<a href="/work123">книга</a>', work_url: blocks}


@pytest.mark.asyncio
async def test_run_opinions_collects_and_writes(opinion_db: OlapDatabase, fake_client) -> None:
    pages = _fantlab_pages(TITLE, [POSITIVE_RU, POSITIVE_RU, NEGATIVE_RU, NEUTRAL_RU])
    for url, body in pages.items():
        fake_client.pages[url] = body

    report = await service.run_opinions(
        opinion_db,
        fake_client,
        sources=("fantlab",),
        limit=5,
        min_reviews=1,
        run_id="op-1",
    )

    assert report.reviews_stored >= 3
    assert report.stats["books_targeted"] == 1
    assert report.sentiment_source == "lexicon"

    rows = opinion_db.query("SELECT * FROM mart_book_opinion WHERE run_id = 'op-1'")
    assert len(rows) == 1
    row = rows[0]
    assert row["book_id"] == BOOK_ID
    assert row["stream"] == "second_wave"
    assert row["positive"] + row["neutral"] + row["negative"] == row["reviews_total"]
    assert row["positive_share"] + row["neutral_share"] + row["negative_share"] == 100
    assert opinion_db.scalar("SELECT COUNT(*) FROM review_raw") >= 3

    share = opinion_db.scalar(
        "SELECT sentiment_pos_share FROM fact_interest_daily WHERE book_id = ? AND date_id = ?",
        [BOOK_ID, AS_OF],
    )
    assert share is not None


@pytest.mark.asyncio
async def test_run_opinions_is_idempotent(opinion_db: OlapDatabase, fake_client) -> None:
    pages = _fantlab_pages(TITLE, [POSITIVE_RU, NEGATIVE_RU, NEUTRAL_RU])
    for url, body in pages.items():
        fake_client.pages[url] = body

    await service.run_opinions(
        opinion_db, fake_client, sources=("fantlab",), min_reviews=1, run_id="op-1"
    )
    first_reviews = opinion_db.scalar("SELECT COUNT(*) FROM review_raw")
    await service.run_opinions(
        opinion_db, fake_client, sources=("fantlab",), min_reviews=1, run_id="op-1"
    )

    assert opinion_db.scalar("SELECT COUNT(*) FROM mart_book_opinion WHERE run_id = 'op-1'") == 1
    assert opinion_db.scalar("SELECT COUNT(*) FROM review_raw") == first_reviews


@pytest.mark.asyncio
async def test_degraded_source_is_recorded_and_run_continues(
    opinion_db: OlapDatabase, fake_client, monkeypatch
) -> None:
    pages = _fantlab_pages(TITLE, [POSITIVE_RU, NEGATIVE_RU, NEUTRAL_RU])
    for url, body in pages.items():
        fake_client.pages[url] = body

    async def failing_scraper(*args, **kwargs):
        raise RuntimeError("network down")

    monkeypatch.setitem(service.SCRAPERS, "goodreads", failing_scraper)

    report = await service.run_opinions(
        opinion_db,
        fake_client,
        sources=("fantlab", "goodreads"),
        min_reviews=1,
        run_id="op-degraded",
    )

    assert "goodreads" in report.degraded_sources
    assert report.reviews_stored >= 3
    assert (
        opinion_db.scalar("SELECT reviews_stored FROM opinion_run WHERE run_id = 'op-degraded'")
        >= 3
    )


@pytest.mark.asyncio
async def test_no_reviews_gives_coverage_note_without_crash(
    opinion_db: OlapDatabase, fake_client
) -> None:
    report = await service.run_opinions(
        opinion_db,
        fake_client,
        sources=("fantlab",),
        min_reviews=1,
        run_id="op-empty",
    )

    assert report.reviews_stored == 0
    assert report.stats["books_with_reviews"] == 0
    row = opinion_db.query("SELECT * FROM mart_book_opinion WHERE run_id = 'op-empty'")[0]
    assert row["reviews_total"] == 0
    assert row["coverage_note"]
