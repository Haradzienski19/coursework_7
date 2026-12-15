import httpx
import pytest

from src.collectors.base import HttpClient


def _client(handler, attempts: int = 3) -> HttpClient:
    transport = httpx.MockTransport(handler)
    return HttpClient(
        delay_seconds=0.0,
        retry_attempts=attempts,
        retry_backoff_seconds=0.0,
        retry_max_delay_seconds=0.0,
        transport=transport,
    )


async def test_retries_429_and_succeeds() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if len(calls) == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, text="slow down")
        return httpx.Response(200, text="ok")

    client = _client(handler)
    async with client:
        result = await client.get_text("https://example.org/data")

    assert result.ok
    assert result.text == "ok"
    assert result.status == 200
    assert len(calls) == 2


async def test_exhausted_retries_return_last_status() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, text="unavailable")

    client = _client(handler, attempts=3)
    async with client:
        result = await client.get_text("https://example.org/data")

    assert result.status == 503
    assert not result.ok
    assert len(calls) == 3


async def test_network_error_is_retried() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, text="ok")

    client = _client(handler)
    async with client:
        result = await client.get_text("https://example.org/data")

    assert result.status == 200
    assert len(calls) == 2


async def test_non_retryable_status_is_not_repeated() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(404, text="missing")

    client = _client(handler)
    async with client:
        result = await client.get_text("https://example.org/data")

    assert result.status == 404
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("header", "expected"),
    [("7", 7.0), ("bad", 2.0), (None, 2.0)],
)
def test_retry_delay_prefers_retry_after(header: str | None, expected: float) -> None:
    client = HttpClient(retry_backoff_seconds=2.0, retry_max_delay_seconds=30.0)
    headers = {"Retry-After": header} if header else {}
    response = httpx.Response(429, headers=headers)
    assert client._retry_delay(1, response) == expected


def test_retry_delay_is_capped_and_grows_exponentially() -> None:
    client = HttpClient(retry_backoff_seconds=2.0, retry_max_delay_seconds=5.0)

    assert client._retry_delay(1) == 2.0
    assert client._retry_delay(2) == 4.0
    assert client._retry_delay(3) == 5.0
