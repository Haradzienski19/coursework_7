"""Сбор отзывов с Фантлаба по известному названию книги."""

from __future__ import annotations

import logging
import re
from urllib.parse import quote

from src.collectors.secondary_search.parsing import (
    MAX_REVIEWS,
    SourceResult,
    TextFetcher,
    best_match_url,
    collect_reviews_from_urls,
)

LOGGER = logging.getLogger(__name__)

BASE_URL = "https://fantlab.ru"
MIN_REVIEW_LEN = 60

SEARCH_URLS = (
    "https://fantlab.ru/searchmain?searchstr={query}&mode=works",
    "https://fantlab.ru/search?q={query}",
)

WORK_URL_PATTERN = r"/work\d+"
_WORK_ID = re.compile(r"/work(\d+)")

REVIEW_SELECTORS = (
    "div.response",
    "div[class*='response']",
    "div.review-text",
    "div.wform-text",
    "div[id^='response']",
    "article",
    "blockquote",
    "div[class*='review']",
)


def build_search_urls(query: str) -> list[str]:
    encoded = quote(query, encoding="utf-8")
    return [template.format(query=encoded) for template in SEARCH_URLS]


def build_review_urls(work_id: str, max_pages: int = 5) -> list[str]:
    """Формирует список страниц с отзывами, включая пагинацию."""
    work_url = f"{BASE_URL}/work{work_id}"
    urls = [work_url, f"{work_url}/responses", f"{work_url}/otzyvy", f"{work_url}/reviews"]
    for page in range(2, max_pages + 1):
        urls.extend(
            [
                f"{work_url}/responses?page={page}",
                f"{work_url}/responsespage{page}",
                f"{work_url}/otzyvy?page={page}",
                f"{work_url}/reviews?page={page}",
            ]
        )
    return urls


async def scrape_fantlab(
    client: TextFetcher,
    query: str,
    max_reviews: int = 80,
) -> SourceResult | None:
    """Ищет произведение и собирает отзывы; ``None`` — если ничего не найдено."""
    search_html = ""
    for url in build_search_urls(query):
        result = await client.get_text(url)
        if result.ok:
            search_html = result.text
            break
    if not search_html:
        return None

    work_url = best_match_url(search_html, (WORK_URL_PATTERN,), query, base=BASE_URL)
    match = _WORK_ID.search(work_url)
    if not work_url or match is None:
        LOGGER.info("Фантлаб: релевантное произведение не найдено для запроса %r", query)
        return None

    work_id = match.group(1)
    reviews = await collect_reviews_from_urls(
        client,
        build_review_urls(work_id),
        REVIEW_SELECTORS,
        min_len=MIN_REVIEW_LEN,
        max_items=min(max_reviews, MAX_REVIEWS),
    )
    if not reviews:
        return None
    return SourceResult(site="Fantlab", url=work_url, reviews=reviews)
