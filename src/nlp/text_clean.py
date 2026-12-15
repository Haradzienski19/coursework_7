"""Очистка и нормализация текста отзывов."""

from __future__ import annotations

import re

SPOILER_PAREN = re.compile(r"\(view spoiler\)[^)]*\(hide spoiler\)", re.IGNORECASE)
SPOILER_TAG = re.compile(r"\[spoiler\][^\[]*\[/spoiler\]", re.IGNORECASE)
HTML_TAG = re.compile(r"<[^>]+>")
URL = re.compile(r"http\S+|www\.\S+")
WHITESPACE = re.compile(r"\s+")
LATIN = re.compile(r"[a-zA-Z]")
CYRILLIC = re.compile(r"[а-яА-ЯёЁ]")

DEFAULT_MAX_CHARS = 2000


def normalize_whitespace(text: str) -> str:
    """Схлопывает последовательности пробельных символов."""
    return WHITESPACE.sub(" ", text or "").strip()


def strip_html(text: str) -> str:
    """Удаляет HTML-теги и декодирует базовые сущности."""
    if not text:
        return ""
    cleaned = re.sub(r"<(script|style).*?</\1>", " ", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = HTML_TAG.sub(" ", cleaned)
    cleaned = cleaned.replace("&nbsp;", " ").replace("&amp;", "&")
    return normalize_whitespace(cleaned)


def clean_text(text: str, max_chars: int = DEFAULT_MAX_CHARS) -> str:
    """Удаляет спойлеры, HTML и ссылки, ограничивает длину отзыва."""
    if not text:
        return ""
    cleaned = SPOILER_PAREN.sub(" ", text)
    cleaned = SPOILER_TAG.sub(" ", cleaned)
    cleaned = HTML_TAG.sub(" ", cleaned)
    cleaned = URL.sub("", cleaned)
    cleaned = normalize_whitespace(cleaned)
    return cleaned[:max_chars]


def _share(text: str, pattern: re.Pattern[str], sample_chars: int = 300) -> float:
    sample = (text or "")[:sample_chars]
    if not sample:
        return 0.0
    return len(pattern.findall(sample)) / len(sample)


def latin_share(text: str, sample_chars: int = 300) -> float:
    """Доля латинских букв в начале текста."""
    return _share(text, LATIN, sample_chars)


def cyrillic_share(text: str, sample_chars: int = 300) -> float:
    """Доля кириллических букв в начале текста."""
    return _share(text, CYRILLIC, sample_chars)
