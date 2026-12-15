"""Проверки контентного фильтра: литература против служебных записей."""

from src.collectors.models import BookMetadata
from src.olap.quality import (
    QUALITY_NON_LITERARY,
    QUALITY_OK,
    QUALITY_SERVICE,
    assess_book,
    assess_metadata,
)


def test_cookbook_is_non_literary() -> None:
    verdict = assess_book(title="The Anarchist Cookbook")
    assert verdict.status == QUALITY_NON_LITERARY
    assert "cookbook" in (verdict.reason or "")


def test_russian_cookbook_is_non_literary() -> None:
    verdict = assess_book(title="Поваренная книга анархиста")
    assert verdict.status == QUALITY_NON_LITERARY


def test_manual_and_reference_are_non_literary() -> None:
    assert assess_book(title="User Manual for Device").status == QUALITY_NON_LITERARY
    assert assess_book(title="Справочник радиолюбителя").status == QUALITY_NON_LITERARY


def test_non_literary_genre_is_filtered() -> None:
    verdict = assess_book(title="Домашняя кухня", genres=("Кулинария",))
    assert verdict.status == QUALITY_NON_LITERARY


def test_nonfiction_history_stays_published() -> None:
    verdict = assess_book(title="История Европы", genres=("История",))
    assert verdict.status == QUALITY_OK


def test_novel_stays_published() -> None:
    assert assess_book(title="Преступление и наказание", genres=("Роман",)).status == QUALITY_OK


def test_service_title_without_label() -> None:
    assert assess_book(title="Q548044").status == QUALITY_SERVICE
    assert assess_book(title="").status == QUALITY_SERVICE


def test_explicit_non_literary_id() -> None:
    verdict = assess_book(book_id="wd:Q486292", title="Безобидное название")
    assert verdict.status == QUALITY_NON_LITERARY
    assert "редакционный" in (verdict.reason or "")


def test_assess_metadata_uses_genres() -> None:
    book = BookMetadata(
        book_id="wd:Q1",
        title="Руководство пользователя",
        discovery_source="wikidata_literary",
        genres=("Manual",),
        wikidata_id="Q1",
    )
    assert assess_metadata(book).status == QUALITY_NON_LITERARY
