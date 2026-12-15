import json
from pathlib import Path

import pytest

from src.collectors.base import FetchResult
from src.olap.db import OlapDatabase

DATE_IDS = (20240101, 20240102, 20240103)

TREND_RUN_ID = "trend:test:0001"
OPINION_RUN_ID = "opinion:test:0001"
EXPERT_RUN_ID = "expert:test:0001"
AS_OF = 20240103


class FakeHttpClient:
    """Подменяет HttpClient в тестах, не выполняя сетевых запросов."""

    def __init__(
        self,
        pages: dict[str, str] | None = None,
        posts: dict[str, str] | None = None,
        default_status: int = 404,
    ) -> None:
        self.pages = pages or {}
        self.posts = posts or {}
        self.default_status = default_status
        self.get_requests: list[str] = []
        self.post_requests: list[tuple[str, str]] = []

    def _result(self, url: str, body: str | None) -> FetchResult:
        if body is None:
            return FetchResult(url=url, text="", status=self.default_status, from_cache=False)
        return FetchResult(url=url, text=body, status=200, from_cache=False)

    async def get_text(self, url: str, **kwargs: object) -> FetchResult:
        self.get_requests.append(url)
        return self._result(url, self.pages.get(url))

    async def post_text(
        self,
        url: str,
        data: str | bytes | None = None,
        json_body: object | None = None,
        **kwargs: object,
    ) -> FetchResult:
        payload = data.decode("utf-8") if isinstance(data, bytes) else str(data or "")
        self.post_requests.append((url, payload))
        return self._result(url, self.posts.get(url))


@pytest.fixture()
def fake_client() -> FakeHttpClient:
    return FakeHttpClient()


def seed_olap(db: OlapDatabase) -> None:
    """Небольшой синтетический куб: 2 региона, 2 жанра, 3 книги, 2 источника."""
    db.insert_rows(
        "dim_date",
        [
            {
                "date_id": date_id,
                "full_date": f"{str(date_id)[:4]}-{str(date_id)[4:6]}-{str(date_id)[6:]}",
                "year": 2024,
                "quarter": 1,
                "month": 1,
                "iso_week": 1,
                "day_of_week": index + 1,
            }
            for index, date_id in enumerate(DATE_IDS)
        ],
        key_columns=["date_id"],
    )
    db.insert_rows(
        "dim_author",
        [
            {"author_id": "a1", "name": "Автор Один", "country": "Россия", "era": "современность"},
            {"author_id": "a2", "name": "Author Two", "country": "Japan", "era": "XX век"},
        ],
        key_columns=["author_id"],
    )
    db.insert_rows(
        "dim_book",
        [
            {
                "book_id": "b1",
                "title": "Новая книга",
                "original_language": "ru",
                "has_ru_translation": True,
                "first_published_year": 2020,
                "age_category": "new",
                "author_id": "a1",
                "discovery_source": "wikimedia_top",
            },
            {
                "book_id": "b2",
                "title": "Классика",
                "original_language": "ru",
                "has_ru_translation": True,
                "first_published_year": 1990,
                "age_category": "classic",
                "author_id": "a1",
                "discovery_source": "openlibrary_trending",
            },
            {
                "book_id": "b3",
                "title": "World Poetry",
                "original_language": "en",
                "has_ru_translation": False,
                "first_published_year": 2018,
                "age_category": "backlist",
                "author_id": "a2",
                "discovery_source": "nobel",
            },
        ],
        key_columns=["book_id"],
    )
    db.insert_rows(
        "dim_direction",
        [
            {
                "direction_id": "d_ru_novel",
                "macro_region": "Россия",
                "genre": "роман",
                "form": "проза",
                "tag": "современная проза",
            },
            {
                "direction_id": "d_world_poetry",
                "macro_region": "Япония",
                "genre": "поэзия",
                "form": "поэзия",
                "tag": "восточные мотивы",
            },
        ],
        key_columns=["direction_id"],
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
            },
            {
                "source_id": "wikimedia_en",
                "name": "Wikimedia Pageviews EN",
                "contour": "World",
                "metric_type": "pageviews",
                "base_url": "https://en.wikipedia.org",
                "language": "en",
            },
            {
                "source_id": "fantlab",
                "name": "Фантлаб",
                "contour": "RU",
                "metric_type": "mentions",
                "base_url": "https://fantlab.ru",
                "language": "ru",
            },
        ],
        key_columns=["source_id"],
    )
    db.insert_rows(
        "bridge_book_direction",
        [
            {"book_id": "b1", "direction_id": "d_ru_novel", "weight": 1.0},
            {"book_id": "b2", "direction_id": "d_ru_novel", "weight": 1.0},
            {"book_id": "b3", "direction_id": "d_world_poetry", "weight": 1.0},
        ],
        key_columns=["book_id", "direction_id"],
    )
    db.insert_rows(
        "fact_interest_daily",
        [
            {
                "date_id": DATE_IDS[0],
                "book_id": "b1",
                "source_id": "wikimedia_ru",
                "views_count": 100,
                "mentions_count": 0,
                "z_score_30": 0.5,
                "accel_7_30": 0.1,
            },
            {
                "date_id": DATE_IDS[1],
                "book_id": "b1",
                "source_id": "wikimedia_ru",
                "views_count": 200,
                "mentions_count": 0,
                "z_score_30": 0.8,
                "accel_7_30": 0.2,
            },
            {
                "date_id": DATE_IDS[2],
                "book_id": "b1",
                "source_id": "wikimedia_ru",
                "views_count": 300,
                "mentions_count": 0,
                "z_score_30": 1.0,
                "accel_7_30": 0.5,
            },
            {
                "date_id": DATE_IDS[1],
                "book_id": "b1",
                "source_id": "fantlab",
                "views_count": 0,
                "mentions_count": 5,
                "z_score_30": None,
                "accel_7_30": None,
            },
            *[
                {
                    "date_id": date_id,
                    "book_id": "b2",
                    "source_id": "wikimedia_ru",
                    "views_count": 50,
                    "mentions_count": 0,
                    "z_score_30": 0.1,
                    "accel_7_30": 0.0,
                }
                for date_id in DATE_IDS
            ],
            *[
                {
                    "date_id": date_id,
                    "book_id": "b3",
                    "source_id": "wikimedia_en",
                    "views_count": views,
                    "mentions_count": 0,
                    "z_score_30": z_score,
                    "accel_7_30": 0.3,
                }
                for date_id, views, z_score in zip(
                    DATE_IDS, (10, 20, 30), (1.5, 1.8, 2.0), strict=True
                )
            ],
        ],
        key_columns=["date_id", "book_id", "source_id"],
    )
    db.insert_rows(
        "etl_run",
        [
            {
                "run_id": "run-test",
                "started_at": "2024-01-04 10:00:00",
                "finished_at": "2024-01-04 10:05:00",
                "params": "{}",
                "status": "ok",
                "books_loaded": 3,
                "fact_rows": 10,
                "notes": None,
            }
        ],
        key_columns=["run_id"],
    )
    db.insert_rows(
        "source_status",
        [
            {
                "run_id": "run-test",
                "source_id": "wikimedia_ru",
                "status": "ok",
                "requests": 3,
                "errors": 0,
                "message": None,
            },
            {
                "run_id": "run-test",
                "source_id": "fantlab",
                "status": "degraded",
                "requests": 5,
                "errors": 2,
                "message": "timeout",
            },
        ],
        key_columns=["run_id", "source_id"],
    )


@pytest.fixture()
def olap_db() -> OlapDatabase:
    db = OlapDatabase(":memory:")
    db.initialize()
    seed_olap(db)
    try:
        yield db
    finally:
        db.close()


def seed_marts(db: OlapDatabase) -> None:
    """Синтетические витрины трендов, мнений и карточек «Почему»."""
    db.insert_rows(
        "trend_run",
        [
            {
                "run_id": TREND_RUN_ID,
                "as_of": AS_OF,
                "thresholds": "{}",
                "books_scanned": 3,
                "signals": 2,
                "status": "ok",
            }
        ],
        key_columns=["run_id"],
    )
    db.insert_rows(
        "opinion_run",
        [
            {
                "run_id": OPINION_RUN_ID,
                "as_of": AS_OF,
                "trend_run_id": TREND_RUN_ID,
                "sources": "[]",
                "books_targeted": 2,
                "books_with_reviews": 1,
                "reviews_stored": 4,
                "degraded": 0,
                "sentiment_source": "lexicon",
                "status": "ok",
            }
        ],
        key_columns=["run_id"],
    )
    db.insert_rows(
        "expert_run",
        [
            {
                "run_id": EXPERT_RUN_ID,
                "as_of": AS_OF,
                "trend_run_id": TREND_RUN_ID,
                "opinion_run_id": OPINION_RUN_ID,
                "books_targeted": 2,
                "cards_built": 1,
                "cards_verified": 1,
                "facts_total": 1,
                "llm_used": 0,
                "status": "ok",
            }
        ],
        key_columns=["run_id"],
    )
    db.insert_rows(
        "mart_book_trend",
        [
            {
                "run_id": TREND_RUN_ID,
                "as_of": AS_OF,
                "book_id": "b1",
                "stream": "new_wave",
                "score": 3.2,
                "z_score_30": 2.1,
                "accel_7_30": 0.8,
                "views_30": 300,
                "views_365": 1200,
                "ru_share_30": 0.9,
                "world_share_30": 0.1,
                "rank": 1,
                "flags": "world_leads_ru",
                "evidence_json": "{}",
            },
            {
                "run_id": TREND_RUN_ID,
                "as_of": AS_OF,
                "book_id": "b3",
                "stream": "rising_early",
                "score": 1.4,
                "z_score_30": 1.8,
                "accel_7_30": 0.6,
                "views_30": 30,
                "views_365": 90,
                "ru_share_30": 0.0,
                "world_share_30": 1.0,
                "rank": 1,
                "flags": "",
                "evidence_json": "{}",
            },
        ],
        key_columns=["run_id", "book_id"],
    )
    db.insert_rows(
        "mart_direction_trend",
        [
            {
                "run_id": TREND_RUN_ID,
                "as_of": AS_OF,
                "direction_id": "d_ru_novel",
                "score": 3.2,
                "trend_books": 1,
                "avg_z": 2.1,
                "ru_views": 300,
                "world_views": 0,
                "top_book_ids": "b1",
                "rank": 1,
            }
        ],
        key_columns=["run_id", "direction_id"],
    )
    db.insert_rows(
        "mart_book_opinion",
        [
            {
                "run_id": OPINION_RUN_ID,
                "as_of": AS_OF,
                "book_id": "b1",
                "stream": "new_wave",
                "reviews_total": 4,
                "positive": 3,
                "neutral": 1,
                "negative": 0,
                "positive_share": 75.0,
                "neutral_share": 25.0,
                "negative_share": 0.0,
                "sentiment_source": "lexicon",
                "themes_pos_json": "[]",
                "themes_neg_json": "[]",
                "topics_json": "[]",
                "theme_summary": "сюжет и герои",
                "sources_json": "[]",
                "coverage_note": "даты отзывов недоступны",
            }
        ],
        key_columns=["run_id", "book_id"],
    )
    card = {
        "schema_version": 1,
        "book_id": "b1",
        "title": "Новая книга",
        "as_of": AS_OF,
        "stream": "new_wave",
        "disclaimer": "Аналитическая гипотеза.",
        "coverage": {},
        "sources": [{"id": "source-1", "name": "Wikidata", "url": "https://www.wikidata.org/"}],
        "sections": [
            {
                "code": "why",
                "title": "Почему интересен сейчас",
                "claims": [
                    {
                        "text": "Рост просмотров подтверждён метрикой витрины.",
                        "confidence": 0.9,
                        "evidence": [
                            {
                                "fact_id": "metric:b1:0001",
                                "fact_type": "metric",
                                "statement": "views_30 вырос",
                                "source_kind": "internal",
                                "source_name": "fact_interest_daily",
                                "source_url": None,
                            }
                        ],
                    }
                ],
            }
        ],
    }
    contrast = {
        "book_vs_background": [{"term": "атмосфера", "log_odds": 2.3}],
        "praise_terms": [{"term": "язык", "log_odds": 1.7}],
        "criticism_terms": [],
        "background_reviews": 10,
        "coverage_note": "контраст по praise/criticism",
    }
    db.insert_rows(
        "mart_book_explain",
        [
            {
                "run_id": EXPERT_RUN_ID,
                "as_of": AS_OF,
                "book_id": "b1",
                "stream": "new_wave",
                "title_snapshot": "Новая книга",
                "trigger_count": 2,
                "contrast_json": json.dumps(contrast, ensure_ascii=False),
                "card_json": json.dumps(card, ensure_ascii=False),
                "sources_json": json.dumps(card["sources"], ensure_ascii=False),
                "claims_total": 1,
                "claims_verified": 1,
                "verification_json": "{}",
                "coverage_note": "контраст по praise/criticism",
                "llm_used": False,
            }
        ],
        key_columns=["run_id", "book_id"],
    )


@pytest.fixture()
def seeded_db() -> OlapDatabase:
    """In-memory куб с витринами трендов, мнений и карточек."""
    db = OlapDatabase(":memory:")
    db.initialize()
    seed_olap(db)
    seed_marts(db)
    try:
        yield db
    finally:
        db.close()


@pytest.fixture()
def api_client(tmp_path: Path):
    """TestClient поверх временного файлового снимка с витринами."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from src.api import deps
    from src.api.config import ApiSettings
    from src.api.main import app

    db_path = tmp_path / "snapshot.duckdb"
    writer = OlapDatabase(str(db_path))
    writer.initialize()
    seed_olap(writer)
    seed_marts(writer)
    writer.close()

    settings = ApiSettings(
        db_path=db_path,
        enable_live=False,
        default_limit=50,
        live_max_reviews=5,
        live_timeout_seconds=5.0,
    )
    app.dependency_overrides[deps.get_settings] = lambda: settings
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
