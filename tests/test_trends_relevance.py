"""Проверки объяснимой оценки релевантности и систематизации трендов."""

from src.trends.relevance import (
    RELEVANCE_WEIGHTS,
    SEARCH_WEIGHTS,
    attach_relevance,
    attach_search_relevance,
    build_groups,
    score_search_relevance,
    score_trend_relevance,
    sort_by_relevance,
    sort_by_search_relevance,
)


def _book(**overrides: object) -> dict:
    data: dict = {
        "book_id": "b1",
        "title": "Тестовая книга",
        "stream": "new_wave",
        "rank": 1,
        "score": 3.5,
        "z_score_30": 3.0,
        "accel_7_30": 1.5,
        "views_30": 1200,
        "ru_share_30": 0.7,
        "world_share_30": 0.3,
        "first_published_year": 2020,
        "age_category": "contemporary",
        "author": "Автор",
        "flags": [],
        "reasons": ["рост просмотров", "упоминания в СМИ"],
        "has_explain": True,
        "opinion": {
            "reviews_total": 24,
            "positive_share": 70.0,
            "neutral_share": 20.0,
            "negative_share": 10.0,
        },
    }
    data.update(overrides)
    return data


def test_weights_sum_to_one() -> None:
    assert abs(sum(RELEVANCE_WEIGHTS.values()) - 1.0) < 1e-9


def test_score_is_bounded_and_explained() -> None:
    score = score_trend_relevance(_book())
    payload = score.to_dict()
    assert 0.0 <= payload["total"] <= 100.0
    assert payload["band"] in {"high", "medium", "low"}
    assert {item["code"] for item in payload["components"]} == set(RELEVANCE_WEIGHTS)
    for item in payload["components"]:
        assert item["contribution"] >= 0.0


def test_sparse_book_scores_lower_than_rich_book() -> None:
    rich = score_trend_relevance(_book()).total
    sparse = score_trend_relevance(
        _book(
            author=None,
            first_published_year=None,
            age_category=None,
            z_score_30=0.1,
            accel_7_30=0.0,
            reasons=[],
            has_explain=False,
            opinion=None,
        )
    ).total
    assert sparse < rich


def test_attach_relevance_adds_systematization() -> None:
    enriched = attach_relevance(_book())
    assert enriched["relevance"]["total"] > 0
    system = enriched["systematization"]
    assert system["band"] == enriched["relevance"]["band"]
    assert system["contour"] == "ru"
    assert system["completeness"] == "full"
    assert system["source"] == "new_wave"


def test_sort_by_relevance_orders_desc() -> None:
    high = attach_relevance(_book(book_id="high"))
    low = attach_relevance(_book(book_id="low", z_score_30=0.1, accel_7_30=0.0, opinion=None))
    ordered = sort_by_relevance([low, high])
    assert ordered[0]["book_id"] == "high"


def test_build_groups_counts_by_dimension() -> None:
    items = [
        attach_relevance(_book(book_id="a", ru_share_30=0.9, world_share_30=0.1)),
        attach_relevance(_book(book_id="b", ru_share_30=0.1, world_share_30=0.9)),
    ]
    groups = build_groups(items, "contour")
    keys = {group["key"]: group["count"] for group in groups}
    assert keys.get("ru") == 1
    assert keys.get("world") == 1
    assert build_groups(items, "unknown") == []


def test_build_groups_counts_by_origin_with_labels() -> None:
    items = [
        attach_relevance(_book(book_id="a", origin="ru_work")),
        attach_relevance(_book(book_id="b", origin="world_work")),
        attach_relevance(_book(book_id="c", origin="ru_work")),
    ]
    groups = build_groups(items, "origin")
    by_key = {group["key"]: group for group in groups}
    assert by_key["ru_work"]["count"] == 2
    assert by_key["ru_work"]["label"] == "русскоязычное произведение"
    assert by_key["world_work"]["count"] == 1


def _search_hit(**overrides: object) -> dict:
    data: dict = {
        "book_id": "s1",
        "title": "Новая книга",
        "original_title": "New Book",
        "author": "Автор Один",
        "language": "русский",
        "first_published_year": 2020,
        "quality_status": "ok",
        "origin": "ru_work",
        "discovery_source": "fantlab",
        "z_score_30": 2.0,
        "accel_7_30": 0.5,
        "views_30": 300,
        "has_explain": True,
        "opinion": {"reviews_total": 10, "positive_share": 80.0, "negative_share": 5.0},
    }
    data.update(overrides)
    return data


def test_search_weights_sum_to_one() -> None:
    assert abs(sum(SEARCH_WEIGHTS.values()) - 1.0) < 1e-9


def test_search_text_match_prefers_exact_title() -> None:
    exact = score_search_relevance(_search_hit(title="Война и мир"), "война и мир")
    partial = score_search_relevance(_search_hit(title="Мир и война"), "война и мир")
    assert exact.total > partial.total
    assert exact.band in {"high", "medium", "low"}
    codes = {component.code for component in exact.components}
    assert codes == set(SEARCH_WEIGHTS)


def test_attach_search_relevance_adds_systematization() -> None:
    enriched = attach_search_relevance(_search_hit(), "книга")
    assert enriched["relevance"]["total"] > 0
    system = enriched["systematization"]
    assert system["band"] == enriched["relevance"]["band"]
    assert system["origin"] == "ru_work"
    assert system["source"] == "fantlab"
    assert system["completeness"] in {"full", "partial", "sparse"}


def test_sort_by_search_relevance_orders_desc() -> None:
    high = attach_search_relevance(_search_hit(book_id="high", title="Война и мир"), "война")
    low = attach_search_relevance(
        _search_hit(book_id="low", title="Другое", original_title="Other", z_score_30=0.0),
        "война",
    )
    ordered = sort_by_search_relevance([low, high])
    assert ordered[0]["book_id"] == "high"


def test_build_groups_by_source_dimension() -> None:
    items = [
        attach_search_relevance(_search_hit(book_id="a", discovery_source="fantlab"), "книга"),
        attach_search_relevance(_search_hit(book_id="b", discovery_source="fantlab"), "книга"),
        attach_search_relevance(_search_hit(book_id="c", discovery_source="nobel"), "книга"),
    ]
    groups = build_groups(items, "source")
    by_key = {group["key"]: group["count"] for group in groups}
    assert by_key["fantlab"] == 2
    assert by_key["nobel"] == 1
