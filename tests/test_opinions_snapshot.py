import pytest

from src.config import DEMO_DB_PATH
from src.olap.db import OlapDatabase

pytestmark = pytest.mark.slow

ALLOWED_SENTIMENT_SOURCES = {"lexicon", "transformer"}
ALLOWED_REVIEW_SOURCES = {"Fantlab", "Labirint", "Goodreads"}


@pytest.fixture(scope="module")
def snapshot_db() -> OlapDatabase:
    if not DEMO_DB_PATH.exists():
        pytest.skip(f"Нет снимка {DEMO_DB_PATH}: сначала выполните scripts/build_snapshot.py")
    db = OlapDatabase(DEMO_DB_PATH, read_only=True)
    try:
        yield db
    finally:
        db.close()


def test_snapshot_opinion_mart_is_consistent(snapshot_db: OlapDatabase) -> None:
    total = int(snapshot_db.scalar("SELECT COUNT(*) FROM mart_book_opinion") or 0)
    if total == 0:
        pytest.skip("Витрины мнений не заполнены: выполните scripts/analyze_opinions.py")

    broken = int(
        snapshot_db.scalar(
            """
            SELECT COUNT(*) FROM mart_book_opinion
            WHERE positive + neutral + negative <> reviews_total
            """
        )
        or 0
    )
    assert broken == 0

    sources = {
        row["sentiment_source"]
        for row in snapshot_db.query("SELECT DISTINCT sentiment_source FROM mart_book_opinion")
    }
    assert sources <= ALLOWED_SENTIMENT_SOURCES


def test_snapshot_reviews_have_provenance(snapshot_db: OlapDatabase) -> None:
    reviews = int(snapshot_db.scalar("SELECT COUNT(*) FROM review_raw") or 0)
    if reviews == 0:
        pytest.skip("Сырые отзывы не сохранены в снимке")

    unknown = {
        row["source_id"] for row in snapshot_db.query("SELECT DISTINCT source_id FROM review_raw")
    } - ALLOWED_REVIEW_SOURCES
    assert not unknown, f"неизвестные источники отзывов: {sorted(unknown)}"

    missing_url = int(
        snapshot_db.scalar(
            "SELECT COUNT(*) FROM review_raw WHERE source_url IS NULL OR source_url = ''"
        )
        or 0
    )
    assert missing_url == 0

    orphan = int(
        snapshot_db.scalar(
            """
            SELECT COUNT(*) FROM review_raw AS r
            LEFT JOIN dim_book AS b ON b.book_id = r.book_id
            WHERE b.book_id IS NULL
            """
        )
        or 0
    )
    assert orphan == 0
