import pytest

pytest.importorskip("fastapi")

from src.api.config import ApiSettings  # noqa: E402
from src.api.deps import get_settings, reset_settings  # noqa: E402
from src.api.repository import _sanitize_card  # noqa: E402


def test_health(api_client) -> None:
    response = api_client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert isinstance(payload["cache_available"], bool)
    assert payload["snapshot_available"] is True
    assert payload["schema_version"] >= 4
    assert payload["as_of"] == 20240103


def test_version(api_client) -> None:
    response = api_client.get("/api/version")
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "ЛитТренд"
    assert payload["stage"] == 6


def test_index_page(api_client) -> None:
    response = api_client.get("/")
    assert response.status_code == 200
    assert "ЛитТренд" in response.text
    assert "/static/js/app.js" in response.text


def test_meta(api_client) -> None:
    payload = api_client.get("/api/meta").json()
    assert payload["as_of"] == 20240103
    assert payload["counts"]["dim_book"] == 3
    assert payload["counts"]["mart_book_trend"] == 2
    assert payload["trends"]["run_id"] == "trend:test:0001"
    assert payload["explanations"]["run_id"] == "expert:test:0001"
    assert payload["live_enabled"] is False
    assert any(source["source_id"] == "fantlab" for source in payload["sources"])


def test_trends_now(api_client) -> None:
    payload = api_client.get("/api/trends/now").json()
    assert payload["stream"] == "now"
    assert payload["count"] == 1
    book = payload["items"][0]
    assert book["book_id"] == "b1"
    assert book["stream"] == "new_wave"
    assert book["has_explain"] is True
    assert book["opinion"]["reviews_total"] == 4
    assert book["flags"] == ["world_leads_ru"]


def test_trends_rising(api_client) -> None:
    payload = api_client.get("/api/trends/rising").json()
    assert payload["stream"] == "rising_early"
    assert payload["count"] == 1
    assert payload["items"][0]["book_id"] == "b3"


def test_trends_limit(api_client) -> None:
    payload = api_client.get("/api/trends/now", params={"limit": 0}).json()
    assert "detail" in payload


def test_directions_and_detail(api_client) -> None:
    listing = api_client.get("/api/directions").json()
    assert listing["count"] == 1
    direction = listing["items"][0]
    assert direction["direction_id"] == "d_ru_novel"
    assert direction["books_total"] == 2
    assert direction["trend_books"] == 1
    assert direction["ru_books"] == 1
    assert direction["world_books"] == 1
    assert direction["ru_books"] <= direction["trend_books"]
    assert direction["world_books"] <= direction["trend_books"]

    detail = api_client.get("/api/directions/d_ru_novel").json()
    assert detail["direction"]["genre"] == "роман"
    assert detail["books"]
    assert detail["books"][0]["book_id"] == "b1"


def test_direction_not_found(api_client) -> None:
    response = api_client.get("/api/directions/absent")
    assert response.status_code == 404


def test_olap_rollup(api_client) -> None:
    payload = api_client.get("/api/olap/rollup").json()
    assert payload["count"] > 0
    assert {"book", "genre", "region", "total"} <= set(payload["levels"])


def test_olap_slice(api_client) -> None:
    payload = api_client.get("/api/olap/slice", params={"contour": "RU"}).json()
    assert payload["contour"] == "RU"
    assert payload["count"] >= 1
    assert all(item["points"] >= 1 for item in payload["items"])


def test_olap_slice_rejects_bad_contour(api_client) -> None:
    response = api_client.get("/api/olap/slice", params={"contour": "Mars"})
    assert response.status_code == 422


def test_olap_dice(api_client) -> None:
    payload = api_client.get("/api/olap/dice", params={"region": ["Россия"]}).json()
    assert payload["groups"][0]["dimension"] == "region"
    assert payload["count"] >= 1


def test_book_series(api_client) -> None:
    payload = api_client.get("/api/books/b1/series").json()
    assert payload["book_id"] == "b1"
    assert payload["title"] == "Новая книга"
    assert len(payload["points"]) == 3
    assert payload["points"][0]["date_id"] == 20240101


def test_nobel(api_client) -> None:
    payload = api_client.get("/api/nobel").json()
    assert payload["official_reference"].startswith("https://www.nobelprize.org/")
    assert payload["count"] == 1
    entry = payload["items"][0]
    assert entry["book_id"] == "b3"
    assert entry["stream"] == "rising_early"


def test_search_offline(api_client) -> None:
    payload = api_client.get("/api/search", params={"q": "книга"}).json()
    assert payload["mode"] == "offline"
    assert payload["count"] == 1
    item = payload["items"][0]
    assert item["book_id"] == "b1"
    assert item["relevance"]["total"] > 0
    assert item["systematization"]["band"] == item["relevance"]["band"]
    assert item["origin"] in {"ru_work", "ru_source", "translated", "world_work"}


def test_search_offline_relevance_sort_and_group(api_client) -> None:
    payload = api_client.get(
        "/api/search", params={"q": "книга", "sort": "relevance", "group": "relevance"}
    ).json()
    assert payload["sort"] == "relevance"
    assert payload["group"] == "relevance"
    assert payload["groups"]
    assert sum(group["count"] for group in payload["groups"]) == payload["count"]
    totals = [item["relevance"]["total"] for item in payload["items"]]
    assert totals == sorted(totals, reverse=True)


def test_search_offline_group_by_origin(api_client) -> None:
    payload = api_client.get("/api/search", params={"q": "книга", "group": "origin"}).json()
    assert payload["group"] == "origin"
    assert payload["groups"]
    for group in payload["groups"]:
        assert group["dimension"] == "origin"
        assert group["label"]


def test_search_offline_invalid_sort(api_client) -> None:
    response = api_client.get("/api/search", params={"q": "книга", "sort": "bad"})
    assert response.status_code == 422


def test_search_offline_short_query(api_client) -> None:
    response = api_client.get("/api/search", params={"q": "к"})
    assert response.status_code == 422


def test_explain(api_client) -> None:
    payload = api_client.get("/api/explain/b1").json()
    assert payload["book_id"] == "b1"
    assert payload["claims_verified"] == 1
    assert payload["card"]["sections"][0]["code"] == "why"
    assert payload["sources"][0]["name"] == "Wikidata"
    assert payload["contrast"]["book_vs_background"][0]["term"] == "атмосфера"


def test_explain_not_found(api_client) -> None:
    response = api_client.get("/api/explain/absent")
    assert response.status_code == 404


def test_sanitize_card_drops_invalid_evidence_urls() -> None:
    card = {
        "sections": [
            {
                "code": "why",
                "claims": [
                    {
                        "text": "Утверждение",
                        "confidence": 0.5,
                        "evidence": [
                            {
                                "source_kind": "external",
                                "source_name": "Q12345",
                                "source_url": ("http://www.wikidata.org/.well-known/genid/abc"),
                            },
                            {
                                "source_kind": "external",
                                "source_name": "Q12345",
                                "source_url": "https://ru.wikipedia.org/wiki/Book",
                            },
                        ],
                    }
                ],
            }
        ]
    }
    cleaned = _sanitize_card(card)
    evidence = cleaned["sections"][0]["claims"][0]["evidence"]
    assert evidence[0]["source_url"] is None
    assert evidence[0]["source_name"] is None
    assert evidence[1]["source_url"] == "https://ru.wikipedia.org/wiki/Book"
    assert evidence[1]["source_name"] == "https://ru.wikipedia.org/wiki/Book"


def test_search_live_disabled(api_client) -> None:
    response = api_client.post("/api/search/live", json={"title": "Тестовая книга"})
    assert response.status_code == 403


def test_search_live_validation(api_client) -> None:
    response = api_client.post("/api/search/live", json={"title": "x"})
    assert response.status_code == 422


def test_models_comparison(api_client) -> None:
    payload = api_client.get("/api/models/comparison").json()
    assert isinstance(payload["available"], bool)
    if payload["available"]:
        assert payload["models"]


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    reset_settings()
    monkeypatch.setenv("API_ENABLE_LIVE", "0")
    monkeypatch.setenv("API_DEFAULT_LIMIT", "7")
    monkeypatch.setenv("LITTREND_DB", str(tmp_path / "custom.duckdb"))
    settings = ApiSettings.from_env()
    assert settings.enable_live is False
    assert settings.default_limit == 7
    assert settings.db_path == (tmp_path / "custom.duckdb").resolve()
    reset_settings()


def test_settings_dependency_is_cached() -> None:
    reset_settings()
    first = get_settings()
    assert first is get_settings()
    reset_settings()
