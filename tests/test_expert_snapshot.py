import json

import pytest

from src.config import DEMO_DB_PATH
from src.expert.service import run_explanations
from src.olap.db import OlapDatabase

pytestmark = pytest.mark.slow

ALLOWED_SOURCE_KINDS = {"external", "internal", "review"}


@pytest.fixture(scope="module")
def snapshot_db() -> OlapDatabase:
    if not DEMO_DB_PATH.exists():
        pytest.skip(f"Нет снимка {DEMO_DB_PATH}: сначала выполните scripts/build_snapshot.py")
    db = OlapDatabase(DEMO_DB_PATH, read_only=True)
    try:
        yield db
    finally:
        db.close()


def _latest_expert_run(db: OlapDatabase) -> str | None:
    value = db.scalar("SELECT MAX(run_id) FROM mart_book_explain")
    return str(value) if value is not None else None


def test_snapshot_has_verified_cards(snapshot_db: OlapDatabase) -> None:
    run_id = _latest_expert_run(snapshot_db)
    if run_id is None:
        pytest.skip("Карточки не построены: выполните scripts/build_explanations.py")

    total = int(
        snapshot_db.scalar("SELECT COUNT(*) FROM mart_book_explain WHERE run_id = ?", [run_id]) or 0
    )
    assert total >= 20, f"ожидается не менее 20 карточек, получено {total}"

    broken = int(
        snapshot_db.scalar(
            "SELECT COUNT(*) FROM mart_book_explain WHERE run_id = ? AND claims_verified <> claims_total",
            [run_id],
        )
        or 0
    )
    assert broken == 0


def test_snapshot_cards_have_external_links(snapshot_db: OlapDatabase) -> None:
    run_id = _latest_expert_run(snapshot_db)
    if run_id is None:
        pytest.skip("Карточки не построены")
    rows = snapshot_db.query(
        "SELECT book_id, sources_json, contrast_json FROM mart_book_explain WHERE run_id = ?",
        [run_id],
    )
    assert rows
    for row in rows:
        sources = json.loads(row["sources_json"] or "[]")
        assert any(str(item.get("url", "")).startswith("http") for item in sources), row["book_id"]


def test_snapshot_facts_have_provenance(snapshot_db: OlapDatabase) -> None:
    run_id = _latest_expert_run(snapshot_db)
    if run_id is None:
        pytest.skip("Карточки не построены")

    kinds = {
        row["source_kind"]
        for row in snapshot_db.query(
            "SELECT DISTINCT source_kind FROM explain_fact WHERE run_id = ?", [run_id]
        )
    }
    assert kinds <= ALLOWED_SOURCE_KINDS

    broken = int(
        snapshot_db.scalar(
            """
            SELECT COUNT(*) FROM explain_fact
            WHERE run_id = ? AND source_kind IN ('external', 'review')
              AND (source_url IS NULL OR source_url NOT LIKE 'http%')
            """,
            [run_id],
        )
        or 0
    )
    assert broken == 0

    orphan = int(
        snapshot_db.scalar(
            """
            SELECT COUNT(*) FROM explain_fact AS f
            LEFT JOIN dim_book AS b ON b.book_id = f.book_id
            WHERE f.run_id = ? AND b.book_id IS NULL
            """,
            [run_id],
        )
        or 0
    )
    assert orphan == 0


def test_snapshot_explain_view_is_queryable(snapshot_db: OlapDatabase) -> None:
    run_id = _latest_expert_run(snapshot_db)
    if run_id is None:
        pytest.skip("Карточки не построены")
    count = int(
        snapshot_db.scalar("SELECT COUNT(*) FROM v_book_explain WHERE run_id = ?", [run_id]) or 0
    )
    assert count >= 20


def test_snapshot_explanations_are_deterministic(snapshot_db: OlapDatabase) -> None:
    run_id = _latest_expert_run(snapshot_db)
    if run_id is None:
        pytest.skip("Карточки не построены")

    import asyncio

    first = asyncio.run(run_explanations(snapshot_db, limit=3, write_marts=False))
    second = asyncio.run(run_explanations(snapshot_db, limit=3, write_marts=False))
    first_cards = {item.book_id: item.to_dict()["card"] for item in first.explanations}
    second_cards = {item.book_id: item.to_dict()["card"] for item in second.explanations}
    assert first_cards == second_cards
