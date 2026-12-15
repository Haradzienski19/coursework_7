"""Происхождение книги и управляемая квота русскоязычных произведений."""

from __future__ import annotations

from datetime import date

from src.collectors.models import BookMetadata
from src.olap.origin import (
    ORIGIN_RU_SOURCE,
    ORIGIN_RU_WORK,
    ORIGIN_TRANSLATED,
    ORIGIN_WORLD,
    classify_origin,
    is_russian_language,
    origin_label,
)
from src.olap.snapshot import select_books


def _book(
    book_id: str,
    title: str,
    language: str | None,
    year: int | None,
    discovery_source: str = "wikidata_literary_ru",
    sitelinks: dict[str, str] | None = None,
) -> BookMetadata:
    return BookMetadata(
        book_id=book_id,
        title=title,
        discovery_source=discovery_source,
        first_published_year=year,
        original_language=language,
        sitelinks=sitelinks or {"ru": title},
    )


def test_is_russian_language_markers() -> None:
    assert is_russian_language("русский язык")
    assert is_russian_language("Русский")
    assert not is_russian_language("английский язык")
    assert not is_russian_language(None)


def test_classify_origin_priority() -> None:
    assert classify_origin("русский язык") == ORIGIN_RU_WORK
    assert classify_origin("русский язык", discovery_source="fantlab") == ORIGIN_RU_WORK
    assert classify_origin("английский язык", discovery_source="livelib") == ORIGIN_RU_SOURCE
    assert classify_origin("английский язык", has_ru_translation=True) == ORIGIN_TRANSLATED
    assert classify_origin("английский язык") == ORIGIN_WORLD
    assert classify_origin(None) == ORIGIN_WORLD


def test_origin_labels_are_human_readable() -> None:
    assert origin_label(ORIGIN_RU_WORK) == "русскоязычное произведение"
    assert origin_label("unknown-origin") == origin_label(ORIGIN_WORLD)


def test_select_books_reserves_ru_work_quota() -> None:
    end = date(2024, 1, 3)
    ru_books = [_book(f"wd:RU{i}", f"Русская книга {i}", "русский язык", 2010) for i in range(6)]
    world_books = [
        _book(f"wd:EN{i}", f"World book {i}", "английский язык", 2012) for i in range(10)
    ]
    selected = select_books(
        [*world_books, *ru_books], max_books=10, end_date=end, ru_quota_share=0.4
    )
    ru_selected = [
        book for book in selected if classify_origin(book.original_language) == ORIGIN_RU_WORK
    ]
    assert len(selected) == 10
    assert len(ru_selected) >= 4


def test_select_books_returns_quota_to_common_pool_when_no_ru_works() -> None:
    end = date(2024, 1, 3)
    books = [_book(f"wd:EN{i}", f"World {i}", "английский язык", 2012) for i in range(10)]
    selected = select_books(books, max_books=10, end_date=end, ru_quota_share=0.4)
    assert len(selected) == 10
