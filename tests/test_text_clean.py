from src.nlp.text_clean import (
    clean_text,
    cyrillic_share,
    latin_share,
    normalize_whitespace,
    strip_html,
)


def test_strip_html_removes_tags_and_entities() -> None:
    assert strip_html("<p>Hello&nbsp;world</p>") == "Hello world"
    assert strip_html("<script>alert(1)</script>Text") == "Text"


def test_clean_text_removes_links_and_spoilers() -> None:
    raw = "Good book https://example.com (view spoiler)secret(hide spoiler) end"
    cleaned = clean_text(raw)
    assert "https://" not in cleaned
    assert "secret" not in cleaned
    assert cleaned.startswith("Good book")


def test_clean_text_truncates() -> None:
    assert len(clean_text("a" * 5000)) == 2000


def test_normalize_whitespace() -> None:
    assert normalize_whitespace("  a \n\t b  ") == "a b"


def test_language_shares() -> None:
    assert latin_share("English text") > 0.5
    assert cyrillic_share("Русский текст") > 0.5
    assert latin_share("Русский текст") == 0.0
    assert cyrillic_share("English text") == 0.0
    assert latin_share("") == 0.0
