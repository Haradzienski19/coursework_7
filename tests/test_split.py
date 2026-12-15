import pytest

from src.nlp.dataset import ReviewRecord
from src.nlp.split import (
    assert_no_group_leak,
    book_overlap_count,
    graph_component_stats,
    grouped_cv_splits,
    grouped_train_test_split,
    leaked_train_test_split,
    user_overlap_share,
)


def _records(total: int = 200, books: int = 40, users: int = 50) -> list[ReviewRecord]:
    return [
        ReviewRecord(
            review_id=f"r{index}",
            book_id=f"b{index % books}",
            user_id=f"u{index % users}",
            rating=(index % 5) + 1,
            text=f"review text number {index} about the book and its story",
        )
        for index in range(total)
    ]


def test_grouped_split_has_no_book_leak() -> None:
    split = grouped_train_test_split(_records())
    assert split.report.is_clean
    assert split.report.book_overlap == 0
    assert_no_group_leak(split.train, split.test, "book_id")


def test_grouped_split_is_reproducible() -> None:
    first = grouped_train_test_split(_records(), random_state=42)
    second = grouped_train_test_split(_records(), random_state=42)
    assert [record.review_id for record in first.test] == [
        record.review_id for record in second.test
    ]


def test_grouped_split_preserves_all_records() -> None:
    records = _records()
    split = grouped_train_test_split(records)
    assert len(split.train) + len(split.test) == len(records)
    assert {record.review_id for record in split.train}.isdisjoint(
        {record.review_id for record in split.test}
    )


def test_leaked_split_actually_leaks() -> None:
    split = leaked_train_test_split(_records())
    assert split.report.book_overlap > 0
    assert split.report.user_overlap_share > 0
    assert not split.report.is_clean


def test_overlap_helpers() -> None:
    train = [ReviewRecord("r1", "b1", "u1", 5, "text")]
    test = [
        ReviewRecord("r2", "b1", "u2", 4, "text"),
        ReviewRecord("r3", "b2", "u1", 3, "text"),
        ReviewRecord("r4", "b3", "u3", 2, "text"),
    ]
    assert book_overlap_count(train, test) == 1
    assert user_overlap_share(train, test) == pytest.approx(1 / 3)


def test_grouped_cv_keeps_groups_intact() -> None:
    records = _records()
    folds = grouped_cv_splits(records, n_splits=5)
    assert len(folds) == 5
    for train, test in folds:
        assert_no_group_leak(train, test, "book_id")
        assert train and test


def test_graph_components_detect_dominant_cluster() -> None:
    records = [ReviewRecord(f"r{index}", "b1", f"u{index}", 5, "text") for index in range(5)] + [
        ReviewRecord("r9", "b2", "u9", 5, "text")
    ]
    stats = graph_component_stats(records)
    assert stats["components"] == 2.0
    assert stats["largest_records"] == 5.0
    assert stats["largest_share"] == pytest.approx(5 / 6, abs=1e-3)


def test_assert_no_group_leak_raises() -> None:
    train = [ReviewRecord("r1", "b1", "u1", 5, "text")]
    test = [ReviewRecord("r2", "b1", "u2", 4, "text")]
    with pytest.raises(AssertionError, match="Утечка"):
        assert_no_group_leak(train, test, "book_id")
