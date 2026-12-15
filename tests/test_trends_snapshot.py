import pytest

from src.config import DEMO_DB_PATH
from src.olap.db import OlapDatabase
from src.trends import STREAMS, detect_trends

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def snapshot_db() -> OlapDatabase:
    if not DEMO_DB_PATH.exists():
        pytest.skip(f"Нет снимка {DEMO_DB_PATH}: сначала выполните scripts/build_snapshot.py")
    db = OlapDatabase(DEMO_DB_PATH, read_only=True)
    try:
        yield db
    finally:
        db.close()


def test_snapshot_detector_fills_all_streams(snapshot_db: OlapDatabase) -> None:
    report = detect_trends(snapshot_db, write_marts=False)
    counts = report.stream_counts()
    assert report.books_scanned >= 500
    for stream in STREAMS:
        assert counts[stream] >= 1, f"поток {stream} пуст на реальном снимке"


def test_snapshot_signals_have_provenance_and_reasons(snapshot_db: OlapDatabase) -> None:
    report = detect_trends(snapshot_db, write_marts=False)
    candidates = {
        (row["book_id"], row["discovery_source"])
        for row in snapshot_db.query("SELECT book_id, discovery_source FROM stg_candidate")
    }
    books = {
        row["book_id"]: row["discovery_source"]
        for row in snapshot_db.query("SELECT book_id, discovery_source FROM dim_book")
    }
    for signal in report.signals:
        source = books[signal.book_id]
        assert (signal.book_id, source) in candidates
        assert signal.reasons
        assert signal.evidence()["metrics"]["z_score_30"] is not None


def test_snapshot_directions_and_nobel(snapshot_db: OlapDatabase) -> None:
    report = detect_trends(snapshot_db, write_marts=False)
    assert report.directions
    assert all(item.trend_books >= 1 for item in report.directions)
    assert report.nobel_cases
    assert all(case.z_score_30 >= report.thresholds.nobel_z for case in report.nobel_cases)
