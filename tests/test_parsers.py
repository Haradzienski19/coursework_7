import pytest

from src.collectors.base import FetchResult
from src.collectors.secondary_search import fantlab, goodreads, labirint
from src.collectors.secondary_search.parsing import (
    best_match_url,
    dedupe_preserve_order,
    extract_json_review_texts,
    extract_reviews_from_html,
    first_match_url,
)

LONG_REVIEW = (
    "Это очень подробный отзыв о книге, в котором читатель разбирает сюжет, "
    "стиль и персонажей, а также делится общим впечатлением от прочтения."
)

EN_REVIEW = (
    "This is a detailed review where the reader discusses the plot, the style "
    "and the characters, and shares an overall impression of the book."
)


class FakeClient:
    """Отдаёт заранее подготовленные страницы без обращения к сети."""

    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.requested: list[str] = []

    async def get_text(self, url: str, **kwargs: object) -> FetchResult:
        self.requested.append(url)
        if url in self.pages:
            return FetchResult(url=url, text=self.pages[url], status=200, from_cache=False)
        return FetchResult(url=url, text="", status=404, from_cache=False)


def test_extract_reviews_by_selector() -> None:
    html = f"<div class='review'><p>{LONG_REVIEW}</p></div>"
    reviews = extract_reviews_from_html(html, ["div.review"], min_len=50)
    assert reviews == [LONG_REVIEW]


def test_extract_reviews_by_class_marker_fallback() -> None:
    html = f"<section class='user-opinion'>{LONG_REVIEW}</section>"
    reviews = extract_reviews_from_html(html, ["div.missing"], min_len=50)
    assert reviews == [LONG_REVIEW]


def test_extract_reviews_drops_short_blocks() -> None:
    html = "<div class='review'>short</div>"
    assert extract_reviews_from_html(html, ["div.review"], min_len=50) == []


def test_dedupe_preserves_order() -> None:
    assert dedupe_preserve_order(["b", "a", "b", "", "a"]) == ["b", "a"]


def test_first_match_url_builds_absolute_link() -> None:
    html = '<a href="/books/42/">book</a>'
    assert (
        first_match_url(html, [r'href="(/books/\d+/)"'], base="https://www.labirint.ru")
        == "https://www.labirint.ru/books/42/"
    )


def test_best_match_url_prefers_relevant_link() -> None:
    html = '<a href="/books/1/">Чужая книга</a><a href="/books/2/">Дюна</a>'
    assert (
        best_match_url(html, [r"/books/\d+/"], "Дюна", base="https://www.labirint.ru")
        == "https://www.labirint.ru/books/2/"
    )


def test_best_match_url_rejects_unrelated() -> None:
    html = '<a href="/books/1/">Чужая книга</a>'
    assert best_match_url(html, [r"/books/\d+/"], "Дюна", base="https://www.labirint.ru") == ""


def test_extract_json_review_texts() -> None:
    payload = {"items": [{"text": LONG_REVIEW}, {"body": "short"}]}
    assert extract_json_review_texts(payload) == [LONG_REVIEW]


@pytest.mark.asyncio
async def test_scrape_fantlab_offline() -> None:
    search_url = fantlab.build_search_urls("Дюна")[0]
    work_url = "https://fantlab.ru/work123"
    client = FakeClient(
        {
            search_url: '<a href="/work123">Дюна</a>',
            work_url: f"<div class='response'>{LONG_REVIEW}</div>",
        }
    )

    result = await fantlab.scrape_fantlab(client, "Дюна")

    assert result is not None
    assert result.site == "Fantlab"
    assert result.url == work_url
    assert result.reviews == [LONG_REVIEW]
    assert work_url in client.requested


@pytest.mark.asyncio
async def test_scrape_labirint_offline() -> None:
    search_url = labirint.build_search_urls("Дюна")[0]
    book_url = "https://www.labirint.ru/books/456/"
    client = FakeClient(
        {
            search_url: '<a href="/books/456/">Дюна</a>',
            book_url: f"<div class='review'>{LONG_REVIEW}</div>",
        }
    )

    result = await labirint.scrape_labirint(client, "Дюна")

    assert result is not None
    assert result.site == "Labirint"
    assert result.url == book_url
    assert result.reviews == [LONG_REVIEW]


@pytest.mark.asyncio
async def test_scrape_labirint_ignores_unrelated_first_link() -> None:
    search_url = labirint.build_search_urls("Дюна")[0]
    book_url = "https://www.labirint.ru/books/456/"
    client = FakeClient(
        {
            search_url: '<a href="/books/111/">Другая книга</a><a href="/books/456/">Дюна</a>',
            book_url: f"<div class='review'>{LONG_REVIEW}</div>",
        }
    )

    result = await labirint.scrape_labirint(client, "Дюна")

    assert result is not None
    assert result.url == book_url
    assert "https://www.labirint.ru/books/111/" not in client.requested


@pytest.mark.asyncio
async def test_scrape_labirint_rejects_unrelated_only() -> None:
    search_url = labirint.build_search_urls("Дюна")[0]
    client = FakeClient({search_url: '<a href="/books/111/">Другая книга</a>'})

    assert await labirint.scrape_labirint(client, "Дюна") is None


@pytest.mark.asyncio
async def test_scrape_goodreads_offline() -> None:
    search_url = goodreads.build_search_urls("Dune")[0]
    book_url = "https://www.goodreads.com/book/show/789-dune"
    client = FakeClient(
        {
            search_url: '<a href="/book/show/789-dune">Dune</a>',
            book_url: f"<div class='reviewText'>{EN_REVIEW}</div>",
        }
    )

    result = await goodreads.scrape_goodreads(client, "Dune")

    assert result is not None
    assert result.site == "Goodreads"
    assert result.url == book_url
    assert result.reviews == [EN_REVIEW]
    assert result.degraded is False


@pytest.mark.asyncio
async def test_scrape_returns_none_without_search_results() -> None:
    client = FakeClient({})
    assert await fantlab.scrape_fantlab(client, "nothing") is None
    assert await labirint.scrape_labirint(client, "nothing") is None
    assert await goodreads.scrape_goodreads(client, "nothing") is None


@pytest.mark.asyncio
async def test_scrape_returns_none_without_book_link() -> None:
    search_url = fantlab.build_search_urls("Дюна")[0]
    client = FakeClient({search_url: "<html>ничего не найдено</html>"})
    assert await fantlab.scrape_fantlab(client, "Дюна") is None


def test_parser_selectors_do_not_disable_ssl() -> None:
    import inspect

    for module in (fantlab, labirint, goodreads):
        source = inspect.getsource(module)
        assert "CERT_NONE" not in source
        assert "verify=False" not in source
