"""Сбор отзывов с Лабиринта по известному названию книги."""

from __future__ import annotations

import logging
from urllib.parse import quote

from src.collectors.secondary_search.parsing import (
    MAX_REVIEWS,
    SourceResult,
    TextFetcher,
    best_match_url,
    collect_reviews_from_urls,
)

LOGGER = logging.getLogger(__name__)

BASE_URL = "https://www.labirint.ru"
MIN_REVIEW_LEN = 60
MAX_PAGES = 4

SEARCH_URLS = (
    "https://www.labirint.ru/search/{query}/?stype=0",
    "https://www.labirint.ru/search/{query}/",
)

BOOK_URL_PATTERNS = (r"/books/\d+/",)

REVIEW_SELECTORS = (
    "div.review",
    "div[class*='review']",
    "div.comment",
    "div[class*='comment']",
    "article",
    "blockquote",
    "p[itemprop='reviewBody']",
    "div[itemprop='reviewBody']",
)


def build_search_urls(query: str) -> list[str]:
    encoded = quote(query, encoding="utf-8")
    return [template.format(query=encoded) for template in SEARCH_URLS]


def build_review_urls(book_url: str, max_pages: int = MAX_PAGES) -> list[str]:
    """Формирует список страниц отзывов книги."""
    separator = "&" if "?" in book_url else "?"
    urls = [book_url, f"{book_url}{separator}display=reviews"]
    for page in range(2, max_pages + 1):
        urls.append(f"{book_url}{separator}page={page}")
        urls.append(f"{book_url}{separator}display=reviews&page={page}")
    return urls


async def scrape_labirint(
    client: TextFetcher,
    query: str,
    max_reviews: int = 60,
) -> SourceResult | None:
    """Ищет книгу и собирает отзывы; ``None`` — если ничего не найдено."""
    search_html = ""
    for url in build_search_urls(query):
        result = await client.get_text(url)
        if result.ok:
            search_html = result.text
            break
    if not search_html:
        return None

    book_url = best_match_url(search_html, BOOK_URL_PATTERNS, query, base=BASE_URL)
    if not book_url:
        LOGGER.info("Лабиринт: релевантная книга не найдена для запроса %r", query)
        return None

    reviews = await collect_reviews_from_urls(
        client,
        build_review_urls(book_url),
        REVIEW_SELECTORS,
        min_len=MIN_REVIEW_LEN,
        max_items=min(max_reviews, MAX_REVIEWS),
    )
    if not reviews:
        return None
    return SourceResult(site="Labirint", url=book_url, reviews=reviews)
