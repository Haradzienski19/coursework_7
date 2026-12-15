from pathlib import Path

import duckdb
import pytest

from src.olap.db import SCHEMA_PATH, OlapDatabase, load_schema_sql, split_statements

REQUIRED_TABLES = {
    "dim_date",
    "dim_author",
    "dim_book",
    "dim_direction",
    "dim_source",
    "bridge_book_direction",
    "fact_interest_daily",
    "stg_candidate",
    "etl_run",
    "source_status",
}

OPINION_TABLES = {"review_raw", "opinion_run", "mart_book_opinion"}
EXPERT_TABLES = {"expert_run", "explain_fact", "mart_book_explain"}


def test_schema_file_exists() -> None:
    assert SCHEMA_PATH.exists()
    sql = load_schema_sql()
    for table in REQUIRED_TABLES | OPINION_TABLES | EXPERT_TABLES:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql


def test_opinion_tables_and_view_exist(olap_db: OlapDatabase) -> None:
    tables = {
        row["table_name"]
        for row in olap_db.query(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        )
    }
    assert tables >= OPINION_TABLES | EXPERT_TABLES
    assert "v_book_opinion" in tables
    assert "v_book_explain" in tables


def test_split_statements_drops_comments() -> None:
    statements = split_statements("-- comment\nSELECT 1;\n\nSELECT 2;")
    assert statements == ["SELECT 1", "SELECT 2"]


def test_initialize_is_idempotent() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    db.initialize()
    tables = {
        row["table_name"]
        for row in db.query(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        )
    }
    assert tables >= REQUIRED_TABLES
    assert {"v_book_daily", "v_book_direction"} <= tables


def test_initialize_migrates_legacy_dim_book(tmp_path: Path) -> None:
    db = OlapDatabase(tmp_path / "legacy.duckdb")
    db.execute(
        """
        CREATE TABLE dim_book (
            book_id VARCHAR PRIMARY KEY,
            title VARCHAR NOT NULL,
            age_category VARCHAR DEFAULT 'unknown',
            author_id VARCHAR
        )
        """
    )
    db.execute("INSERT INTO dim_book (book_id, title) VALUES ('b1', 'Old Book')")
    db.initialize()
    columns = {
        row["column_name"]
        for row in db.query(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_schema = 'main' AND table_name = 'dim_book'
            """
        )
    }
    assert {"quality_status", "quality_reason"} <= columns
    assert db.scalar("SELECT quality_status FROM dim_book WHERE book_id = 'b1'") == "ok"
    assert "cluster_run" in {
        row["table_name"]
        for row in db.query(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
        )
    }
    db.close()


def test_table_counts_on_empty_database() -> None:
    db = OlapDatabase(":memory:")
    db.initialize()
    counts = db.table_counts()
    assert counts["fact_interest_daily"] == 0
    assert set(counts) == {
        "dim_date",
        "dim_author",
        "dim_book",
        "dim_direction",
        "dim_source",
        "bridge_book_direction",
        "fact_interest_daily",
        "stg_candidate",
    }


def test_fact_primary_key_rejects_duplicates(olap_db: OlapDatabase) -> None:
    with pytest.raises(duckdb.Error):
        olap_db.execute(
            """
            INSERT INTO fact_interest_daily (date_id, book_id, source_id, views_count)
            VALUES (20240101, 'b1', 'wikimedia_ru', 1)
            """
        )


def test_star_schema_integrity(olap_db: OlapDatabase) -> None:
    orphan_books = olap_db.scalar(
        """
        SELECT COUNT(*) FROM fact_interest_daily AS f
        LEFT JOIN dim_book AS b ON b.book_id = f.book_id
        WHERE b.book_id IS NULL
        """
    )
    orphan_sources = olap_db.scalar(
        """
        SELECT COUNT(*) FROM fact_interest_daily AS f
        LEFT JOIN dim_source AS s ON s.source_id = f.source_id
        WHERE s.source_id IS NULL
        """
    )
    orphan_dates = olap_db.scalar(
        """
        SELECT COUNT(*) FROM fact_interest_daily AS f
        LEFT JOIN dim_date AS d ON d.date_id = f.date_id
        WHERE d.date_id IS NULL
        """
    )
    assert orphan_books == 0
    assert orphan_sources == 0
    assert orphan_dates == 0


def test_views_are_queryable(olap_db: OlapDatabase) -> None:
    assert olap_db.scalar("SELECT COUNT(*) FROM v_book_daily") == 10
    view_row = olap_db.query(
        "SELECT * FROM v_book_daily WHERE book_id = 'b1' AND source_id = 'wikimedia_ru' ORDER BY date_id"
    )
    assert [row["views_count"] for row in view_row] == [100, 200, 300]


def test_directions_view(olap_db: OlapDatabase) -> None:
    rows = olap_db.query("SELECT * FROM v_book_direction ORDER BY book_id")
    assert [row["book_id"] for row in rows] == ["b1", "b2", "b3"]
    assert rows[0]["macro_region"] == "Россия"


def test_export_snapshot_copies_database(tmp_path: Path) -> None:
    source_path = tmp_path / "main.duckdb"
    db = OlapDatabase(source_path)
    db.initialize()
    db.execute(
        """
        INSERT INTO dim_book (book_id, title, discovery_source)
        VALUES ('b1', 'Книга', 'test')
        """
    )
    target = db.export_snapshot(tmp_path / "demo.duckdb")
    assert target.exists()
    restored = OlapDatabase(target, read_only=True)
    assert restored.scalar("SELECT COUNT(*) FROM dim_book") == 1
    restored.close()
