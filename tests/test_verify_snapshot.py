import pytest

from scripts.verify_snapshot import verify_snapshot


@pytest.mark.parametrize("min_books", [1, 3])
def test_verify_snapshot_passes_on_seeded_cube(olap_db, min_books: int) -> None:
    summary = verify_snapshot(olap_db, min_books)

    assert summary["passed"], summary["checks"]
    assert summary["books_in_dim"] == 3
    assert summary["books_with_series"] == 3
    assert summary["orphan_books"] == 0
    assert summary["orphan_sources"] == 0
    assert set(summary["rollup_levels"]) == {"book", "genre", "region", "total"}
    assert summary["source_statuses"] == {
        "wikimedia_ru": "ok",
        "fantlab": "degraded",
    }


def test_verify_snapshot_fails_below_min_books(olap_db) -> None:
    summary = verify_snapshot(olap_db, min_books=500)

    assert summary["passed"] is False
    assert summary["checks"]["min_books"] is False


def _seed_opinion(db) -> None:
    db.insert_rows(
        "opinion_run",
        [
            {
                "run_id": "op-test",
                "as_of": 20240103,
                "trend_run_id": None,
                "sources": '["fantlab"]',
                "books_targeted": 1,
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
        "mart_book_opinion",
        [
            {
                "run_id": "op-test",
                "as_of": 20240103,
                "book_id": "b1",
                "stream": "second_wave",
                "reviews_total": 4,
                "positive": 2,
                "neutral": 1,
                "negative": 1,
                "positive_share": 50.0,
                "neutral_share": 25.0,
                "negative_share": 25.0,
                "sentiment_source": "lexicon",
            }
        ],
        key_columns=["run_id", "book_id"],
    )


def test_verify_snapshot_checks_filled_opinions(olap_db) -> None:
    _seed_opinion(olap_db)
    summary = verify_snapshot(olap_db, min_books=1, require_opinions=True)

    assert summary["passed"], summary["checks"]
    assert summary["opinions"]["runs"] == 1
    assert summary["opinions"]["books_with_reviews"] == 1
    assert summary["opinions"]["sentiment_sources"] == {"lexicon": 1}
    assert summary["checks"]["opinion_counts_consistent"] is True
    assert summary["checks"]["opinion_shares_consistent"] is True
    assert summary["checks"]["opinion_books_linked"] is True


def test_verify_snapshot_requires_opinions_only_on_demand(olap_db) -> None:
    assert verify_snapshot(olap_db, min_books=1)["passed"] is True

    summary = verify_snapshot(olap_db, min_books=1, require_opinions=True)
    assert summary["passed"] is False
    assert summary["checks"]["opinions_present"] is False


def test_verify_snapshot_detects_inconsistent_opinion_shares(olap_db) -> None:
    _seed_opinion(olap_db)
    olap_db.execute("UPDATE mart_book_opinion SET positive_share = 10 WHERE run_id = 'op-test'")
    summary = verify_snapshot(olap_db, min_books=1)

    assert summary["passed"] is False
    assert summary["checks"]["opinion_shares_consistent"] is False


def _seed_explanations(db) -> None:
    db.insert_rows(
        "expert_run",
        [
            {
                "run_id": "ex-test",
                "as_of": 20240103,
                "books_targeted": 1,
                "cards_built": 1,
                "cards_verified": 1,
                "facts_total": 1,
                "status": "ok",
            }
        ],
        key_columns=["run_id"],
    )
    db.insert_rows(
        "mart_book_explain",
        [
            {
                "run_id": "ex-test",
                "as_of": 20240103,
                "book_id": "b1",
                "title_snapshot": "Новая книга",
                "claims_total": 3,
                "claims_verified": 3,
                "sources_json": '[{"id": "source-1", "name": "Wikidata", "url": "https://x"}]',
            }
        ],
        key_columns=["run_id", "book_id"],
    )
    db.insert_rows(
        "explain_fact",
        [
            {
                "run_id": "ex-test",
                "book_id": "b1",
                "fact_id": "metadata:b1:1",
                "fact_type": "metadata",
                "statement": "Книга",
                "source_kind": "external",
                "source_url": "https://www.wikidata.org/wiki/Q1",
            }
        ],
        key_columns=["run_id", "fact_id"],
    )


def test_verify_snapshot_checks_filled_explanations(olap_db) -> None:
    _seed_explanations(olap_db)
    summary = verify_snapshot(olap_db, min_books=1)

    assert summary["passed"], summary["checks"]
    assert summary["explanations"]["cards"] == 1
    assert summary["explanations"]["facts"] == 1
    assert summary["checks"]["explain_claims_verified"] is True
    assert summary["checks"]["explain_external_links"] is True
    assert summary["checks"]["explain_books_linked"] is True


def test_verify_snapshot_requires_explanations_only_on_demand(olap_db) -> None:
    assert verify_snapshot(olap_db, min_books=1)["passed"] is True

    summary = verify_snapshot(olap_db, min_books=1, require_explanations=True)
    assert summary["passed"] is False
    assert summary["checks"]["explanations_present"] is False
