"""Сбор отзывов с Goodreads по известному названию книги."""

from __future__ import annotations

import logging
from urllib.parse import quote

from src.collectors.secondary_search.parsing import (
    MAX_REVIEWS,
    SourceResult,
    TextFetcher,
    best_match_url,
    extract_reviews_from_html,
)

LOGGER = logging.getLogger(__name__)

BASE_URL = "https://www.goodreads.com"
MIN_REVIEW_LEN = 60
MAX_PAGES = 8

SEARCH_URLS = (
    "https://www.goodreads.com/search?q={query}",
    "https://www.goodreads.com/search?utf8=%E2%9C%93&q={query}",
)

BOOK_LINK_PATTERN = r'/book/show/[^"#?]+'

REVIEW_SELECTORS = (
    "div.TruncatedContent__text",
    "section.ReviewText",
    "div.reviewText",
    "span.ReviewText",
    "article",
    "div[data-testid='review']",
    "div[class*='ReviewText']",
    "div[class*='reviewText']",
)


def build_search_urls(query: str) -> list[str]:
    encoded = quote(query)
    return [template.format(query=encoded) for template in SEARCH_URLS]


def build_page_urls(book_url: str, max_pages: int = MAX_PAGES) -> list[str]:
    separator = "&" if "?" in book_url else "?"
    return [book_url] + [f"{book_url}{separator}page={page}" for page in range(2, max_pages + 1)]


async def scrape_goodreads(
    client: TextFetcher,
    query: str,
    max_reviews: int = MAX_REVIEWS,
) -> SourceResult | None:
    """Ищет книгу и собирает отзывы; ``None`` — если ничего не найдено."""
    search_html = ""
    search_index = 0
    for index, url in enumerate(build_search_urls(query)):
        result = await client.get_text(url)
        if result.ok:
            search_html = result.text
            search_index = index
            break
    if not search_html:
        return None

    book_url = best_match_url(search_html, (BOOK_LINK_PATTERN,), query, base=BASE_URL)
    if not book_url:
        LOGGER.info("Goodreads: релевантная книга не найдена для запроса %r", query)
        return None

    limit = min(max_reviews, MAX_REVIEWS)
    reviews: list[str] = []
    seen: set[str] = set()
    # Деградацией считаем только успех через резервный адрес поиска.
    degraded = search_index > 0

    for page_url in build_page_urls(book_url):
        result = await client.get_text(page_url)
        if not result.ok:
            if not reviews:
                continue
            break

        page_reviews = extract_reviews_from_html(
            result.text, REVIEW_SELECTORS, min_len=MIN_REVIEW_LEN
        )
        new_found = False
        for review in page_reviews:
            if review in seen:
                continue
            seen.add(review)
            reviews.append(review)
            new_found = True
            if len(reviews) >= limit:
                return SourceResult(
                    site="Goodreads",
                    url=book_url,
                    reviews=reviews[:limit],
                    degraded=degraded,
                )
        if not page_reviews and reviews:
            break
        if page_reviews and not new_found and reviews:
            break

    if not reviews:
        return None
    return SourceResult(
        site="Goodreads",
        url=book_url,
        reviews=reviews[:limit],
        degraded=degraded,
    )
