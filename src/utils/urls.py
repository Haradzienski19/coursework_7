"""Проверка и нормализация внешних ссылок и подписей источников."""

from __future__ import annotations

import re
from urllib.parse import urljoin, urlparse

PLACEHOLDER_MARKERS = (
    ".well-known/genid/",
    "genid",
)

_PRIVATE_HOSTS = {
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "::1",
}

_QID_ONLY = re.compile(r"^[Qq]\d+$")
_URI_LIKE = re.compile(r"^(?:https?://|ftp://|_:)", re.IGNORECASE)


def is_valid_http_url(value: object) -> bool:
    """Проверяет, что значение является публичной http(s)-ссылкой."""
    if not isinstance(value, str):
        return False
    raw = value.strip()
    if not raw:
        return False
    lowered = raw.lower()
    if lowered.startswith(("javascript:", "data:", "mailto:", "file:")):
        return False
    if any(marker in lowered for marker in PLACEHOLDER_MARKERS):
        return False
    try:
        parsed = urlparse(raw)
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return False
    host = (parsed.hostname or "").lower()
    if not host or "." not in host:
        return False
    return not (host in _PRIVATE_HOSTS or host.endswith((".local", ".internal")))


def normalize_url(value: object, base: str | None = None) -> str | None:
    """Приводит ссылку к абсолютному виду и отбрасывает небезопасные схемы."""
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.startswith("//"):
        raw = f"https:{raw}"
    if base and not urlparse(raw).scheme:
        raw = urljoin(base, raw)
    return raw if is_valid_http_url(raw) else None


def is_placeholder_label(value: object) -> bool:
    """Отсекает URI, QID и blank-node подписи, которые нельзя показывать."""
    if not isinstance(value, str):
        return True
    label = value.strip()
    if not label:
        return True
    if _URI_LIKE.match(label):
        return True
    if any(marker in label.lower() for marker in PLACEHOLDER_MARKERS):
        return True
    if _QID_ONLY.match(label):
        return True
    return bool(" " not in label and len(label) > 80)


def clean_label(value: object, fallback: str | None = None) -> str | None:
    """Возвращает человекочитаемую подпись или запасной вариант."""
    if isinstance(value, str):
        label = value.strip()
        if label and not is_placeholder_label(label):
            return label
    return fallback


def clean_text_mentions(value: str) -> str:
    """Убирает из текста служебные genid-адреса, оставляя связный текст."""
    pattern = re.compile(r"https?://\S*?\.well-known/genid/\S+", re.IGNORECASE)
    cleaned = pattern.sub("автор не указан", value)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned
