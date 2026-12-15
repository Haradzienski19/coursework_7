import time
from pathlib import Path

import pytest

from src.collectors.base import HttpClient
from src.collectors.http_cache import HttpCache


def test_cache_roundtrip(tmp_path: Path) -> None:
    cache = HttpCache(tmp_path / "cache.sqlite", ttl_hours=24)
    cache.put("https://example.com", 200, "<html>page</html>")

    entry = cache.get("https://example.com")
    assert entry is not None
    assert entry.status == 200
    assert entry.body == "<html>page</html>"
    assert not entry.is_expired(24)


def test_cache_miss(tmp_path: Path) -> None:
    cache = HttpCache(tmp_path / "cache.sqlite", ttl_hours=24)
    assert cache.get("https://example.com/missing") is None


def test_cache_expiry(tmp_path: Path) -> None:
    cache = HttpCache(tmp_path / "cache.sqlite", ttl_hours=24)
    cache.put("https://example.com", 200, "body")
    entry = cache.get("https://example.com")
    assert entry is not None
    assert entry.is_expired(-1)


def test_cache_overwrites_existing_url(tmp_path: Path) -> None:
    cache = HttpCache(tmp_path / "cache.sqlite", ttl_hours=24)
    cache.put("https://example.com", 200, "first")
    cache.put("https://example.com", 200, "second")
    entry = cache.get("https://example.com")
    assert entry is not None
    assert entry.body == "second"


def test_clear_expired_removes_old_rows(tmp_path: Path) -> None:
    cache = HttpCache(tmp_path / "cache.sqlite", ttl_hours=24)
    cache.put("https://example.com", 200, "body")
    removed = cache.clear_expired(ttl_hours=-1)
    assert removed == 1
    assert cache.get("https://example.com") is None


def test_cache_entry_freshness() -> None:
    from src.collectors.http_cache import CacheEntry

    entry = CacheEntry(url="u", fetched_at=time.time(), status=200, body="b")
    assert not entry.is_expired(1)


@pytest.mark.asyncio
async def test_offline_client_uses_expired_cache(tmp_path: Path) -> None:
    cache = HttpCache(tmp_path / "cache.sqlite", ttl_hours=24)
    cache.put("https://example.com/page", 200, "cached body")
    with cache._connect() as connection:
        connection.execute("UPDATE raw_cache SET fetched_at = 0")

    client = HttpClient(cache=cache, offline=True)
    async with client:
        hit = await client.get_text("https://example.com/page")
        miss = await client.get_text("https://example.com/missing")

    assert hit.ok
    assert hit.from_cache
    assert hit.text == "cached body"
    assert not miss.ok
    assert miss.status == 0
