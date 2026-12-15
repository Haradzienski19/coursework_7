"""Асинхронный HTTP-клиент с проверкой SSL, задержками и кэшем."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from src.collectors.http_cache import HttpCache
from src.config import (
    CACHE_TTL_HOURS,
    HTTP_RETRY_ATTEMPTS,
    HTTP_RETRY_BACKOFF_SECONDS,
    HTTP_RETRY_MAX_DELAY_SECONDS,
    HTTP_RETRY_STATUSES,
    HTTP_TIMEOUT_SECONDS,
    HTTP_USER_AGENT,
    REQUEST_DELAY_SECONDS,
    SSL_CA_BUNDLE,
    SSL_VERIFY,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FetchResult:
    url: str
    text: str
    status: int
    from_cache: bool

    @property
    def ok(self) -> bool:
        return self.status == 200 and bool(self.text)


class RateLimiter:
    """Гарантирует паузу между запросами к одному хосту."""

    def __init__(self, delay_seconds: float = REQUEST_DELAY_SECONDS) -> None:
        self.delay_seconds = delay_seconds
        self._last_request: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def wait(self, url: str) -> None:
        host = urlsplit(url).netloc
        async with self._lock:
            now = time.monotonic()
            last = self._last_request.get(host, 0.0)
            remaining = self.delay_seconds - (now - last)
            if remaining > 0:
                await asyncio.sleep(remaining)
            self._last_request[host] = time.monotonic()


class HttpClient:
    """Обёртка над httpx.AsyncClient с кэшированием успешных ответов."""

    def __init__(
        self,
        cache: HttpCache | None = None,
        timeout: float = HTTP_TIMEOUT_SECONDS,
        user_agent: str = HTTP_USER_AGENT,
        delay_seconds: float = REQUEST_DELAY_SECONDS,
        ttl_hours: int = CACHE_TTL_HOURS,
        offline: bool = False,
        retry_attempts: int = HTTP_RETRY_ATTEMPTS,
        retry_backoff_seconds: float = HTTP_RETRY_BACKOFF_SECONDS,
        retry_max_delay_seconds: float = HTTP_RETRY_MAX_DELAY_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.cache = cache
        self.timeout = timeout
        self.user_agent = user_agent
        self.ttl_hours = ttl_hours
        self.offline = offline
        self.retry_attempts = max(1, retry_attempts)
        self.retry_backoff_seconds = retry_backoff_seconds
        self.retry_max_delay_seconds = retry_max_delay_seconds
        self.transport = transport
        self.rate_limiter = RateLimiter(delay_seconds)
        self._client: httpx.AsyncClient | None = None

    def _verify_option(self) -> bool | str:
        if SSL_CA_BUNDLE:
            return SSL_CA_BUNDLE
        return SSL_VERIFY

    async def __aenter__(self) -> HttpClient:
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            follow_redirects=True,
            verify=self._verify_option(),
            headers={
                "User-Agent": self.user_agent,
                "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.6,en;q=0.5",
                "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"),
            },
            transport=self.transport,
        )
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def get_text(
        self,
        url: str,
        use_cache: bool = True,
        ttl_hours: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> FetchResult:
        return await self._request(
            "GET",
            url,
            use_cache=use_cache,
            ttl_hours=ttl_hours,
            headers=headers,
        )

    async def post_text(
        self,
        url: str,
        data: str | bytes | None = None,
        json_body: object | None = None,
        use_cache: bool = True,
        ttl_hours: int | None = None,
        headers: dict[str, str] | None = None,
    ) -> FetchResult:
        """POST-запрос; ключ кэша учитывает тело запроса."""
        if json_body is not None:
            payload = json.dumps(json_body, sort_keys=True)
        elif isinstance(data, bytes):
            payload = data.decode("utf-8", errors="ignore")
        else:
            payload = data or ""
        cache_url = (
            url if not payload else f"{url}#{hashlib.sha1(payload.encode('utf-8')).hexdigest()}"
        )
        return await self._request(
            "POST",
            url,
            use_cache=use_cache,
            ttl_hours=ttl_hours,
            headers=headers,
            data=data,
            json_body=json_body,
            cache_key=cache_url,
        )

    async def _request(
        self,
        method: str,
        url: str,
        *,
        use_cache: bool,
        ttl_hours: int | None,
        headers: dict[str, str] | None,
        data: str | bytes | None = None,
        json_body: object | None = None,
        cache_key: str | None = None,
    ) -> FetchResult:
        ttl = self.ttl_hours if ttl_hours is None else ttl_hours
        key = cache_key or url
        if use_cache and self.cache is not None:
            # В офлайн-режиме просроченный кэш всё ещё лучше сетевого запроса.
            entry = self.cache.get(key, ttl_hours=10**6 if self.offline else ttl)
            if entry is not None:
                return FetchResult(
                    url=url,
                    text=entry.body,
                    status=entry.status,
                    from_cache=True,
                )

        if self.offline:
            LOGGER.warning("Офлайн-режим: в кэше нет %s", key)
            return FetchResult(url=url, text="", status=0, from_cache=False)

        if self._client is None:
            raise RuntimeError("HttpClient используется вне контекстного менеджера")

        response: httpx.Response | None = None
        for attempt in range(1, self.retry_attempts + 1):
            await self.rate_limiter.wait(url)
            try:
                if method == "POST":
                    response = await self._client.post(
                        url, content=data, json=json_body, headers=headers
                    )
                else:
                    response = await self._client.get(url, headers=headers)
            except httpx.HTTPError as error:
                if attempt < self.retry_attempts:
                    delay = self._retry_delay(attempt)
                    LOGGER.warning(
                        "Ошибка запроса %s (%s), повтор %s/%s через %.1f с",
                        url,
                        error,
                        attempt,
                        self.retry_attempts,
                        delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                LOGGER.warning("Ошибка запроса %s: %s", url, error)
                return FetchResult(url=url, text="", status=0, from_cache=False)

            if response.status_code not in HTTP_RETRY_STATUSES:
                break
            if attempt >= self.retry_attempts:
                break
            delay = self._retry_delay(attempt, response)
            LOGGER.warning(
                "Источник %s вернул статус %s, повтор %s/%s через %.1f с",
                url,
                response.status_code,
                attempt,
                self.retry_attempts,
                delay,
            )
            await asyncio.sleep(delay)

        if response is None:
            return FetchResult(url=url, text="", status=0, from_cache=False)

        text = response.text
        if response.status_code == 200 and self.cache is not None:
            self.cache.put(key, response.status_code, text)
        elif response.status_code != 200:
            LOGGER.warning("Источник %s вернул статус %s", url, response.status_code)

        return FetchResult(
            url=url,
            text=text,
            status=response.status_code,
            from_cache=False,
        )

    def _retry_delay(self, attempt: int, response: httpx.Response | None = None) -> float:
        """Задержка перед повтором: Retry-After, иначе экспоненциальный backoff."""
        if response is not None:
            header = response.headers.get("Retry-After")
            if header:
                try:
                    seconds = float(header)
                except ValueError:
                    seconds = 0.0
                if seconds > 0:
                    return min(seconds, self.retry_max_delay_seconds)
        backoff = self.retry_backoff_seconds * (2 ** (attempt - 1))
        return min(backoff, self.retry_max_delay_seconds)
