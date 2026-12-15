import gzip
import json
from pathlib import Path

import pytest

from src.nlp.dataset import group_ids, load_goodreads_dataset

EN_TEXT = "This is a wonderful and engaging story about friendship and loss."
RU_TEXT = "Очень интересная книга, читается легко и увлекательно."

RECORDS = [
    {
        "review_id": "r1",
        "book_id": "b1",
        "user_id": "u1",
        "rating": 5,
        "review_text": EN_TEXT,
    },
    {
        "review_id": "r2",
        "book_id": "b2",
        "user_id": "u2",
        "rating": 0,
        "review_text": EN_TEXT,
    },
    {
        "review_id": "r3",
        "book_id": "b3",
        "user_id": "u3",
        "rating": 4,
        "review_text": "short",
    },
    {
        "review_id": "r4",
        "book_id": "b4",
        "user_id": "u4",
        "rating": 4,
        "review_text": RU_TEXT,
    },
]


def _write_dataset(path: Path, records: list[dict]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def test_filters_and_stats(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "sample.jsonl.gz", RECORDS)
    records, stats = load_goodreads_dataset(dataset, min_text_len=50, language="en")

    assert len(records) == 1
    assert records[0].book_id == "b1"
    assert records[0].user_id == "u1"
    assert stats.scanned == 4
    assert stats.skipped_rating == 1
    assert stats.skipped_short == 1
    assert stats.skipped_language == 1


def test_language_any_keeps_russian(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "sample.jsonl.gz", RECORDS)
    records, _ = load_goodreads_dataset(dataset, min_text_len=50, language="any")
    assert {record.review_id for record in records} == {"r1", "r4"}


def test_reservoir_sampling_is_reproducible(tmp_path: Path) -> None:
    many = [
        {
            "review_id": f"r{index}",
            "book_id": f"b{index}",
            "user_id": f"u{index}",
            "rating": 5,
            "review_text": EN_TEXT,
        }
        for index in range(100)
    ]
    dataset = _write_dataset(tmp_path / "many.jsonl.gz", many)

    first, _ = load_goodreads_dataset(dataset, limit=10, min_text_len=10, seed=42)
    second, _ = load_goodreads_dataset(dataset, limit=10, min_text_len=10, seed=42)

    assert len(first) == 10
    assert [record.review_id for record in first] == [record.review_id for record in second]
    assert len({record.review_id for record in first}) == 10


def test_group_ids(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path / "sample.jsonl.gz", RECORDS)
    records, _ = load_goodreads_dataset(dataset, min_text_len=10, language="any")
    assert group_ids(records, "book_id") == ["b1", "b4"]
    assert group_ids(records, "user_id") == ["u1", "u4"]
    with pytest.raises(ValueError):
        group_ids(records, "review_id")
