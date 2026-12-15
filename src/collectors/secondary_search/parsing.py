"""Общие утилиты разбора HTML и сбора отзывов со страниц книжных сайтов."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from src.collectors.base import FetchResult
from src.utils.urls import normalize_url

LOGGER = logging.getLogger(__name__)

MIN_REVIEW_LEN = 60
MAX_REVIEWS = 120

REVIEW_CLASS_MARKERS = ("review", "opinion", "response", "comment", "text")

# Значимым словом подписи считается буквенно-цифровой токен длиной от трёх
# символов: короткие предлоги и союзы не помогают отличить чужую книгу.
_TOKEN_RE = re.compile(r"[0-9a-zа-яё]+", re.IGNORECASE)

SITE_BASE_URLS: dict[str, str] = {
    "Fantlab": "https://fantlab.ru",
    "Labirint": "https://www.labirint.ru",
    "Goodreads": "https://www.goodreads.com",
}


@dataclass(frozen=True, slots=True)
class SourceResult:
    """Результат сбора отзывов с одного источника."""

    site: str
    url: str
    reviews: list[str]
    degraded: bool = False

    @property
    def review_count(self) -> int:
        return len(self.reviews)

    def as_dict(self) -> dict[str, object]:
        return {
            "site": self.site,
            "url": self.url,
            "review_count": self.review_count,
            "degraded": self.degraded,
            "reviews": self.reviews,
        }


class TextFetcher(Protocol):
    """Минимальный интерфейс HTTP-клиента, нужный парсерам."""

    async def get_text(self, url: str, **kwargs: object) -> FetchResult: ...


def dedupe_preserve_order(items: Sequence[str]) -> list[str]:
    """Убирает пустые значения и дубликаты, сохраняя порядок."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if not item:
            continue
        key = item.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(key)
    return result


def normalize_review_text(text: str) -> str:
    """Убирает HTML-теги и схлопывает пробелы."""
    from src.nlp.text_clean import strip_html

    return strip_html(text or "")


def extract_reviews_from_html(
    html: str,
    selectors: Sequence[str],
    min_len: int = MIN_REVIEW_LEN,
    max_items: int | None = None,
) -> list[str]:
    """Извлекает тексты отзывов: сначала по селекторам, затем по маркерам класса."""
    if not html:
        return []

    soup = BeautifulSoup(html, "html.parser")
    results: list[str] = []

    for selector in selectors:
        blocks = soup.select(selector)
        if not blocks:
            continue
        for block in blocks:
            text = normalize_review_text(block.get_text(" ", strip=True))
            if len(text) >= min_len:
                results.append(text)
        if results:
            break

    if not results:
        for tag in soup.find_all(["article", "section", "blockquote", "div", "p"]):
            classes = " ".join(tag.get("class", []))
            identifier = f"{classes} {tag.get('id') or ''}".lower()
            if not any(marker in identifier for marker in REVIEW_CLASS_MARKERS):
                continue
            text = normalize_review_text(tag.get_text(" ", strip=True))
            if len(text) >= min_len:
                results.append(text)

    unique = dedupe_preserve_order(results)
    if max_items is not None:
        return unique[:max_items]
    return unique


async def collect_reviews_from_urls(
    client: TextFetcher,
    urls: Sequence[str],
    selectors: Sequence[str],
    min_len: int = MIN_REVIEW_LEN,
    max_items: int = MAX_REVIEWS,
) -> list[str]:
    """Последовательно обходит страницы, пока не наберёт ``max_items`` отзывов."""
    collected: list[str] = []
    seen: set[str] = set()

    for url in urls:
        result = await client.get_text(url)
        if not result.ok:
            LOGGER.info("Страница недоступна: %s (статус %s)", url, result.status)
            continue

        page_reviews = extract_reviews_from_html(result.text, selectors, min_len=min_len)
        new_found = False
        for review in page_reviews:
            cleaned = normalize_review_text(review)
            if len(cleaned) < min_len or cleaned in seen:
                continue
            seen.add(cleaned)
            collected.append(cleaned)
            new_found = True
            if len(collected) >= max_items:
                return collected

        if page_reviews and not new_found and collected:
            break

    return collected


def first_match_url(html: str, patterns: Sequence[str], base: str = "") -> str:
    """Возвращает первый абсолютный и безопасный URL из разметки."""
    for pattern in patterns:
        match = re.search(pattern, html, re.IGNORECASE | re.DOTALL)
        if not match:
            continue
        href = match.group(1)
        return normalize_url(href, base or None) or ""
    return ""


def query_tokens(text: str) -> set[str]:
    """Значимые слова запроса или подписи ссылки."""
    return {token for token in _TOKEN_RE.findall((text or "").lower()) if len(token) >= 3}


def candidate_links(html: str, patterns: Sequence[str], base: str = "") -> list[tuple[str, str]]:
    """Возвращает пары (абсолютный URL, подпись) для ссылок, попавших под шаблоны."""
    if not html:
        return []
    compiled = [re.compile(pattern, re.IGNORECASE) for pattern in patterns]
    soup = BeautifulSoup(html, "html.parser")
    best_text: dict[str, str] = {}
    order: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor.get("href") or ""
        if not any(pattern.search(href) for pattern in compiled):
            continue
        url = normalize_url(href, base or None)
        if not url:
            continue
        text = " ".join(anchor.get_text(" ", strip=True).split())
        if url not in best_text:
            order.append(url)
            best_text[url] = text
        elif len(text) > len(best_text[url]):
            best_text[url] = text
    return [(url, best_text[url]) for url in order]


def best_match_url(
    html: str,
    patterns: Sequence[str],
    query: str,
    base: str = "",
    min_score: float = 0.6,
) -> str:
    """Выбирает ссылку, чья подпись лучше всего совпадает с запросом.

    Защищает от привязки отзывов и ссылки к чужой книге: если ни одна подпись
    не совпадает с запросом достаточно уверенно, возвращается пустая строка.
    """
    query_set = query_tokens(query)
    if not query_set:
        return ""
    best_url = ""
    best_key = (0.0, 0)
    for url, text in candidate_links(html, patterns, base):
        tokens = query_tokens(text)
        if not tokens:
            continue
        overlap = query_set & tokens
        if not overlap:
            continue
        score = len(overlap) / len(tokens)
        key = (score, len(overlap))
        if key > best_key:
            best_key = key
            best_url = url
    return best_url if best_key[0] >= min_score else ""


def extract_json_review_texts(data: object, limit: int = MAX_REVIEWS) -> list[str]:
    """Достаёт текстовые поля из вложенного JSON ответа API источника."""
    texts: list[str] = []
    seen: set[str] = set()
    stack: list[object] = [data]
    keys = {"text", "review", "content", "body", "message", "comment", "description"}

    while stack and len(texts) < limit:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, (dict, list)):
                    stack.append(value)
                elif isinstance(value, str) and key.lower() in keys:
                    cleaned = normalize_review_text(value)
                    if len(cleaned) >= MIN_REVIEW_LEN and cleaned not in seen:
                        seen.add(cleaned)
                        texts.append(cleaned)
        elif isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, str):
            cleaned = normalize_review_text(node)
            if len(cleaned) >= MIN_REVIEW_LEN and cleaned not in seen:
                seen.add(cleaned)
                texts.append(cleaned)
    return texts


def parse_json_body(body: str) -> object | None:
    """Безопасно разбирает JSON, возвращая ``None`` при ошибке."""
    try:
        return json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return None


def site_from_url(url: str) -> str:
    """Определяет имя источника по домену."""
    host = urlparse(url).netloc.lower()
    if "fantlab" in host:
        return "Fantlab"
    if "labirint" in host:
        return "Labirint"
    if "goodreads" in host:
        return "Goodreads"
    return host or "unknown"
