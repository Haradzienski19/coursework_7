from collections.abc import Iterator

import pytest

from src.expert.service import (
    build_contexts,
    explain_contexts,
    run_explanations,
    select_targets,
    write_report,
)
from src.olap.db import OlapDatabase

AS_OF = 20240103
BOOK_ID = "wd:Q1"
OTHER_ID = "wd:Q2"

POSITIVE_RU = (
    "Книга отлично и прекрасно написана, сюжет захватывающе увлекает, персонажи яркие, "
    "стиль замечательно выстроен и очень понравилось читателю."
)
NEGATIVE_RU = (
    "Разочарование: сюжет скучный, герои плоские, стиль слабый, "
    "концовка слита, читать было откровенно нудно и неинтересно."
)


def _seed(db: OlapDatabase) -> None:
    db.insert_rows(
        "dim_author",
        [
            {"author_id": "wd:A1", "name": "Автор Один", "awards": ["Премия Тест"]},
            {"author_id": "wd:A2", "name": "Автор Два", "awards": None},
        ],
        key_columns=["author_id"],
    )
    db.insert_rows(
        "dim_book",
        [
            {
                "book_id": BOOK_ID,
                "title": "Первая книга",
                "first_published_year": 1976,
                "inception_year": None,
                "year_basis": "publication",
                "age_category": "classic",
                "original_language": "ru",
                "has_ru_translation": True,
                "author_id": "wd:A1",
                "wikidata_id": "Q1",
                "wikipedia_url_ru": "https://ru.wikipedia.org/wiki/Q1",
                "wikipedia_url_en": "https://en.wikipedia.org/wiki/Q1",
                "discovery_source": "wikidata_literary_ru",
            },
            {
                "book_id": OTHER_ID,
                "title": "Вторая книга",
                "first_published_year": 1990,
                "inception_year": None,
                "year_basis": "publication",
                "age_category": "backlist",
                "original_language": "ru",
                "has_ru_translation": True,
                "author_id": "wd:A2",
                "wikidata_id": "Q2",
                "wikipedia_url_ru": "https://ru.wikipedia.org/wiki/Q2",
                "wikipedia_url_en": None,
                "discovery_source": "wikidata_literary_ru",
            },
        ],
        key_columns=["book_id"],
    )
    db.insert_rows(
        "dim_direction",
        [
            {
                "direction_id": "dir:1",
                "macro_region": "Россия",
                "genre": "роман",
                "form": "проза",
                "tag": None,
            }
        ],
        key_columns=["direction_id"],
    )
    db.insert_rows(
        "dim_source",
        [
            {
                "source_id": "wikimedia_ru",
                "name": "Wikimedia RU",
                "contour": "RU",
                "metric_type": "pageviews",
                "base_url": "https://ru.wikipedia.org",
                "language": "ru",
            }
        ],
        key_columns=["source_id"],
    )
    db.insert_rows(
        "bridge_book_direction",
        [
            {"book_id": BOOK_ID, "direction_id": "dir:1", "weight": 1.0},
            {"book_id": OTHER_ID, "direction_id": "dir:1", "weight": 1.0},
        ],
        key_columns=["book_id", "direction_id"],
    )
    db.insert_rows(
        "fact_interest_daily",
        [
            {
                "date_id": date_id,
                "book_id": book_id,
                "source_id": "wikimedia_ru",
                "views_count": views,
                "z_score_30": 1.0,
                "accel_7_30": 0.2,
            }
            for book_id, series in ((BOOK_ID, (100, 200, 300)), (OTHER_ID, (50, 60, 70)))
            for date_id, views in zip((20240101, 20240102, AS_OF), series, strict=True)
        ],
        key_columns=["date_id", "book_id", "source_id"],
    )
    db.insert_rows(
        "mart_book_trend",
        [
            {
                "run_id": "trend:1",
                "as_of": AS_OF,
                "book_id": BOOK_ID,
                "stream": "second_wave",
                "score": 3.0,
                "rank": 1,
                "flags": "world_leads_ru",
            },
            {
                "run_id": "trend:1",
                "as_of": AS_OF,
                "book_id": OTHER_ID,
                "stream": "new_wave",
                "score": 2.0,
                "rank": 2,
                "flags": "",
            },
        ],
        key_columns=["run_id", "book_id"],
    )
    db.insert_rows(
        "mart_direction_trend",
        [
            {
                "run_id": "trend:1",
                "as_of": AS_OF,
                "direction_id": "dir:1",
                "score": 5.0,
                "trend_books": 2,
                "rank": 1,
                "top_book_ids": f"{BOOK_ID},{OTHER_ID}",
            }
        ],
        key_columns=["run_id", "direction_id"],
    )
    db.insert_rows(
        "mart_book_opinion",
        [
            {
                "run_id": "op-1",
                "as_of": AS_OF,
                "book_id": BOOK_ID,
                "stream": "second_wave",
                "reviews_total": 4,
                "positive": 3,
                "neutral": 0,
                "negative": 1,
                "positive_share": 75.0,
                "neutral_share": 0.0,
                "negative_share": 25.0,
                "sentiment_source": "lexicon",
                "themes_pos_json": '[{"theme": "Сюжет", "score": 80}]',
                "themes_neg_json": '[{"theme": "Темп", "score": 30}]',
                "topics_json": "[]",
                "theme_summary": "Преобладают положительные отзывы",
                "sources_json": '["Fantlab"]',
                "coverage_note": None,
            },
            {
                "run_id": "op-1",
                "as_of": AS_OF,
                "book_id": OTHER_ID,
                "stream": "new_wave",
                "reviews_total": 0,
                "positive": 0,
                "neutral": 0,
                "negative": 0,
                "positive_share": 0.0,
                "neutral_share": 0.0,
                "negative_share": 0.0,
                "sentiment_source": "lexicon",
                "themes_pos_json": "[]",
                "themes_neg_json": "[]",
                "topics_json": "[]",
                "theme_summary": "Отзывов не найдено",
                "sources_json": "[]",
                "coverage_note": "отзывы не найдены",
            },
        ],
        key_columns=["run_id", "book_id"],
    )
    db.insert_rows(
        "review_raw",
        [
            {
                "book_id": BOOK_ID,
                "source_id": "Fantlab",
                "source_url": "https://fantlab.ru/work1",
                "language": "ru",
                "text_hash": "h1",
                "review_text": POSITIVE_RU,
            },
            {
                "book_id": BOOK_ID,
                "source_id": "Fantlab",
                "source_url": "https://fantlab.ru/work1",
                "language": "ru",
                "text_hash": "h2",
                "review_text": NEGATIVE_RU,
            },
            {
                "book_id": OTHER_ID,
                "source_id": "Labirint",
                "source_url": "https://labirint.ru/work2",
                "language": "ru",
                "text_hash": "h3",
                "review_text": "Средняя книга, ничего особенного, обычный текст без деталей",
            },
        ],
        key_columns=["book_id", "source_id", "text_hash"],
    )


@pytest.fixture()
def expert_db() -> Iterator[OlapDatabase]:
    db = OlapDatabase(":memory:")
    db.initialize()
    _seed(db)
    try:
        yield db
    finally:
        db.close()


def test_select_targets_orders_trends_by_rank(expert_db: OlapDatabase) -> None:
    assert select_targets(expert_db) == [BOOK_ID, OTHER_ID]
    assert select_targets(expert_db, limit=1) == [BOOK_ID]


@pytest.mark.asyncio
async def test_run_explanations_writes_verified_cards(expert_db: OlapDatabase) -> None:
    report = await run_explanations(expert_db, limit=10)

    assert report.stats["books_targeted"] == 2
    assert report.stats["cards_verified"] == 2
    assert report.stats["facts_total"] > 0

    rows = expert_db.query("SELECT * FROM mart_book_explain WHERE run_id = ?", [report.run_id])
    assert len(rows) == 2
    for row in rows:
        assert row["claims_total"] == row["claims_verified"]
        assert row["claims_total"] > 0

    fact_count = expert_db.scalar(
        "SELECT COUNT(*) FROM explain_fact WHERE run_id = ?", [report.run_id]
    )
    assert fact_count == report.stats["facts_total"]

    run_row = expert_db.query("SELECT * FROM expert_run WHERE run_id = ?", [report.run_id])[0]
    assert run_row["cards_verified"] == 2
    assert run_row["trend_run_id"] == "trend:1"
    assert run_row["opinion_run_id"] == "op-1"


@pytest.mark.asyncio
async def test_book_without_reviews_still_gets_card(expert_db: OlapDatabase) -> None:
    report = await run_explanations(expert_db, limit=10)
    by_id = {item.book_id: item for item in report.explanations}
    other = by_id[OTHER_ID]
    assert other.claims_total > 0
    assert other.card.coverage["opinions"] is False


@pytest.mark.asyncio
async def test_report_is_deterministic_on_rerun(expert_db: OlapDatabase) -> None:
    first = await run_explanations(expert_db, limit=10, write_marts=False)
    second = await run_explanations(expert_db, limit=10, write_marts=False)
    first_cards = {item.book_id: item.to_dict()["card"] for item in first.explanations}
    second_cards = {item.book_id: item.to_dict()["card"] for item in second.explanations}
    assert first_cards == second_cards


def test_write_report_is_idempotent(expert_db: OlapDatabase) -> None:
    contexts = build_contexts(
        expert_db,
        [BOOK_ID, OTHER_ID],
        as_of=AS_OF,
        trend_run_id="trend:1",
        opinion_run_id="op-1",
        direction_run_id="trend:1",
        features_by_id={},
    )
    report = explain_contexts(
        list(contexts.values()),
        as_of=AS_OF,
        trend_run_id="trend:1",
        opinion_run_id="op-1",
    )
    write_report(expert_db, report)
    write_report(expert_db, report)

    assert expert_db.scalar(
        "SELECT COUNT(*) FROM mart_book_explain WHERE run_id = ?", [report.run_id]
    ) == len(report.explanations)
    assert (
        expert_db.scalar("SELECT COUNT(*) FROM expert_run WHERE run_id = ?", [report.run_id]) == 1
    )
