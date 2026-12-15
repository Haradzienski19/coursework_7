"""Проверки REST API на реальном снимке data/littrend_demo.duckdb."""

from pathlib import Path

import pytest

from src.config import DEMO_DB_PATH
from src.olap.db import OlapDatabase

pytestmark = pytest.mark.slow

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from src.api import deps  # noqa: E402
from src.api.config import ApiSettings  # noqa: E402
from src.api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def snapshot_client():
    if not DEMO_DB_PATH.exists():
        pytest.skip(f"Нет снимка {DEMO_DB_PATH}: сначала выполните scripts/build_snapshot.py")
    db = OlapDatabase(DEMO_DB_PATH, read_only=True)
    settings = ApiSettings(
        db_path=Path(DEMO_DB_PATH),
        enable_live=False,
        default_limit=50,
        live_max_reviews=5,
        live_timeout_seconds=10.0,
    )
    app.dependency_overrides[deps.get_db] = lambda: db
    app.dependency_overrides[deps.get_settings] = lambda: settings
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        db.close()


def test_snapshot_health_and_version(snapshot_client: TestClient) -> None:
    health = snapshot_client.get("/health").json()
    assert health["status"] == "ok"
    assert health["snapshot_available"] is True
    assert health["schema_version"] == 5
    assert health["as_of"] == 20261212

    version = snapshot_client.get("/api/version").json()
    assert version["stage"] == 6


def test_snapshot_meta(snapshot_client: TestClient) -> None:
    payload = snapshot_client.get("/api/meta").json()
    assert payload["counts"]["dim_book"] == 1500
    assert payload["counts"]["books_published"] == 1500
    assert payload["counts"]["books_excluded"] == 0
    assert payload["counts"]["clusters"] == 8
    assert payload["trends"]["run_id"].startswith("trend:")
    assert payload["explanations"]["run_id"].startswith("expert:")
    assert payload["snapshot"]["schema_version"] == 5


def test_snapshot_trends_have_explanations(snapshot_client: TestClient) -> None:
    now = snapshot_client.get("/api/trends/now").json()
    rising = snapshot_client.get("/api/trends/rising").json()
    assert now["count"] >= 1
    assert rising["count"] >= 1
    explained = [item for item in now["items"] + rising["items"] if item["has_explain"]]
    assert explained, "ни один тренд не имеет карточки «Почему»"


def test_snapshot_directions_and_olap(snapshot_client: TestClient) -> None:
    listing = snapshot_client.get("/api/directions").json()
    assert listing["count"] == 4
    direction_id = listing["items"][0]["direction_id"]

    detail = snapshot_client.get(f"/api/directions/{direction_id}").json()
    assert detail["books"]

    rollup = snapshot_client.get("/api/olap/rollup").json()
    assert {"book", "genre", "region", "total"} <= set(rollup["levels"])

    slice_ru = snapshot_client.get("/api/olap/slice", params={"contour": "RU"}).json()
    assert slice_ru["count"] >= 1

    genre = listing["items"][0]["genre"]
    dice = snapshot_client.get("/api/olap/dice", params={"genre": [genre]}).json()
    assert dice["count"] >= 1
    assert all(item["genre"] == genre for item in dice["items"])


def test_snapshot_nobel_case(snapshot_client: TestClient) -> None:
    payload = snapshot_client.get("/api/nobel", params={"limit": 200}).json()
    assert payload["count"] >= 1
    assert payload["official_reference"].startswith("https://www.nobelprize.org/")


def test_snapshot_explain_card(snapshot_client: TestClient) -> None:
    now = snapshot_client.get("/api/trends/now").json()
    explained = next(item for item in now["items"] if item["has_explain"])
    payload = snapshot_client.get(f"/api/explain/{explained['book_id']}").json()
    assert payload["claims_total"] >= 1
    assert payload["claims_verified"] >= 1
    assert payload["sources"]
    assert payload["card"]["sections"]


def test_snapshot_series(snapshot_client: TestClient) -> None:
    now = snapshot_client.get("/api/trends/now").json()
    book_id = now["items"][0]["book_id"]
    payload = snapshot_client.get(f"/api/books/{book_id}/series").json()
    assert payload["points"]
    assert payload["points"][0]["date_id"] < payload["points"][-1]["date_id"]


def test_snapshot_models_comparison(snapshot_client: TestClient) -> None:
    payload = snapshot_client.get("/api/models/comparison").json()
    assert payload["available"] is True
    assert {"logreg", "nb", "svm"} <= set(payload["models"])
    assert payload["rows"]
    # Нейросети (lstm/bert) могут быть доступны или пропущены в зависимости
    # от окружения; для каждого пропуска обязана быть указана причина.
    assert all(item["reason"] for item in payload["unavailable"])
    for name in ("lstm", "bert"):
        if name in payload["models"]:
            assert payload["models"][name].get("status") == "ok"


def test_snapshot_clusters_and_contours(snapshot_client: TestClient) -> None:
    payload = snapshot_client.get("/api/clusters", params={"limit": 20}).json()
    assert payload["count"] >= 1
    assert payload["clusters"]
    assert all(cluster["books"] for cluster in payload["clusters"])
    assert all("trend_books" in cluster for cluster in payload["clusters"])
    assert any(cluster["trend_books"] > 0 for cluster in payload["clusters"])
    assert all(
        book["in_trend"] in (True, False)
        for cluster in payload["clusters"]
        for book in cluster["books"]
    )

    ru = snapshot_client.get("/api/trends/now", params={"contour": "ru"}).json()
    world = snapshot_client.get("/api/trends/now", params={"contour": "world"}).json()
    assert ru["contour"] == "ru"
    assert world["contour"] == "world"
    assert ru["count"] >= 1
    assert world["count"] >= 1
    for item in ru["items"]:
        assert (item["ru_share_30"] or 0) > 0
    for item in world["items"]:
        assert (item["world_share_30"] or 0) > 0

    directions = snapshot_client.get("/api/directions", params={"contour": "all"}).json()
    assert directions["items"]
    for item in directions["items"]:
        assert item["books_total"] >= item["trend_books"]
        assert item["ru_books"] <= item["trend_books"]
        assert item["world_books"] <= item["trend_books"]


def test_snapshot_relevance_and_grouping(snapshot_client: TestClient) -> None:
    payload = snapshot_client.get(
        "/api/trends/now", params={"sort": "relevance", "group": "relevance"}
    ).json()
    assert payload["sort"] == "relevance"
    assert payload["group"] == "relevance"
    assert payload["items"]
    totals = [item["relevance"]["total"] for item in payload["items"]]
    assert totals == sorted(totals, reverse=True)
    for item in payload["items"]:
        assert item["relevance"]["components"]
        assert item["systematization"]["band"] == item["relevance"]["band"]
    assert payload["groups"]
    assert sum(group["count"] for group in payload["groups"]) == payload["count"]


def test_snapshot_search_hides_service_by_default(snapshot_client: TestClient) -> None:
    # В текущем снимке нет служебных записей (все quality_status = "ok"),
    # поэтому проверяем контракт фильтра: по умолчанию скрытые книги не
    # возвращаются, а include_service даёт надмножество результатов.
    default = snapshot_client.get("/api/search", params={"q": "мир"}).json()
    assert default["count"] >= 1
    assert all(item["quality_status"] == "ok" for item in default["items"])

    with_service = snapshot_client.get(
        "/api/search", params={"q": "мир", "include_service": True}
    ).json()
    assert with_service["count"] >= default["count"]
    default_ids = {item["book_id"] for item in default["items"]}
    service_ids = {
        item["book_id"] for item in with_service["items"] if item["quality_status"] != "ok"
    }
    assert not (default_ids & service_ids)


def test_snapshot_search_by_title(snapshot_client: TestClient) -> None:
    payload = snapshot_client.get("/api/search", params={"q": "мир"}).json()
    assert payload["count"] >= 1
