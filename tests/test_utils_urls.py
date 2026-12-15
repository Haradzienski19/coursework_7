"""Проверки ссылок и подписей на границах источников."""

from src.utils.urls import (
    clean_label,
    clean_text_mentions,
    is_placeholder_label,
    is_valid_http_url,
    normalize_url,
)


def test_valid_public_urls() -> None:
    assert is_valid_http_url("https://ru.wikipedia.org/wiki/Book")
    assert is_valid_http_url("http://example.com/path?q=1")


def test_invalid_or_unsafe_urls() -> None:
    assert not is_valid_http_url(None)
    assert not is_valid_http_url("")
    assert not is_valid_http_url("javascript:alert(1)")
    assert not is_valid_http_url("http://localhost:8000/api")
    assert not is_valid_http_url("http://127.0.0.1/x")
    assert not is_valid_http_url("https://example.com/.well-known/genid/abc")
    assert not is_valid_http_url("/wiki/Book")


def test_normalize_url_resolves_relative_and_rejects_placeholders() -> None:
    assert normalize_url("/wiki/Book", "https://ru.wikipedia.org") == (
        "https://ru.wikipedia.org/wiki/Book"
    )
    assert normalize_url("//example.com/a") == "https://example.com/a"
    assert normalize_url("https://www.wikidata.org/.well-known/genid/x") is None
    assert normalize_url("not a url") is None


def test_placeholder_labels_are_detected() -> None:
    assert is_placeholder_label("http://www.wikidata.org/.well-known/genid/abc")
    assert is_placeholder_label("Q12345")
    assert is_placeholder_label("   ")
    assert not is_placeholder_label("Лев Толстой")


def test_clean_label_falls_back_on_service_values() -> None:
    assert clean_label("Q12345") is None
    assert clean_label("http://www.wikidata.org/.well-known/genid/abc") is None
    assert clean_label("Q12345", "автор не указан") == "автор не указан"
    assert clean_label("  Лев Толстой  ") == "Лев Толстой"


def test_clean_text_mentions_replaces_genid_links() -> None:
    text = "Книга автора http://www.wikidata.org/.well-known/genid/abc123 получила премию."
    cleaned = clean_text_mentions(text)
    assert "genid" not in cleaned
    assert "автор не указан" in cleaned
    assert "премию" in cleaned
