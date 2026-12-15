"""Фильтрация неполных нобелевских записей и контекст лауреата."""

from __future__ import annotations

import json
from pathlib import Path

from src.api import repository
from src.olap.db import OlapDatabase


def _seed(db: OlapDatabase) -> None:
    db.insert_rows(
        "dim_author",
        [
            {"author_id": "wd:Q1", "name": "Полный Автор", "country": "США"},
        ],
        key_columns=["author_id"],
    )
    db.insert_rows(
        "dim_book",
        [
            {
                "book_id": "wd:A",
                "title": "Полная книга",
                "author_id": "wd:Q1",
                "first_published_year": 1952,
                "discovery_source": "nobel",
                "quality_status": "ok",
            },
            {
                "book_id": "wd:B",
                "title": "Неполная книга",
                "author_id": None,
                "first_published_year": None,
                "discovery_source": "nobel",
                "quality_status": "ok",
            },
        ],
        key_columns=["book_id"],
    )


def test_load_nobel_filters_incomplete_by_default(tmp_path: Path, monkeypatch) -> None:
    laureates_path = tmp_path / "nobel_laureates.json"
    laureates_path.write_text(
        json.dumps(
            [
                {
                    "name": "Полный Автор",
                    "year": 1952,
                    "motivation": "за достижения",
                    "wikidata_id": "Q1",
                    "country": "США",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(repository, "NOBEL_LAUREATES_PATH", laureates_path)

    db = OlapDatabase(":memory:")
    db.initialize()
    _seed(db)
    try:
        complete = repository.load_nobel_books(db, limit=50)
        assert [item["book_id"] for item in complete] == ["wd:A"]
        assert complete[0]["data_status"] == "complete"
        assert complete[0]["award_year"] == 1952
        assert complete[0]["award_motivation"] == "за достижения"

        with_incomplete = repository.load_nobel_books(db, limit=50, include_incomplete=True)
        ids = {item["book_id"] for item in with_incomplete}
        assert ids == {"wd:A", "wd:B"}
        incomplete = next(item for item in with_incomplete if item["book_id"] == "wd:B")
        assert incomplete["data_status"] == "incomplete"
        assert incomplete["award_year"] is None
    finally:
        db.close()
