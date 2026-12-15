"""Open Library: тренды и поиск произведений."""

from __future__ import annotations

import json
import logging
from urllib.parse import quote

from src.collectors.base import HttpClient
from src.collectors.models import BookMetadata, Candidate, CollectorStats
from src.config import OPENLIBRARY_BASE_URL
from src.olap.transform import age_category, book_id_from_openlibrary, form_from_genres

LOGGER = logging.getLogger(__name__)

LANGUAGE_MAP = {
    "eng": "en",
    "rus": "ru",
    "jpn": "ja",
    "spa": "es",
    "fre": "fr",
    "ger": "de",
    "ita": "it",
    "por": "pt",
    "chi": "zh",
}

TRENDING_PERIODS = ("daily", "weekly", "monthly")


def parse_trending(payload: str | dict, period: str = "daily") -> list[Candidate]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    works = data.get("works") or data.get("docs") or []
    candidates: list[Candidate] = []
    for work in works:
        key = work.get("key") or ""
        title = (work.get("title") or "").strip()
        if not key or not title:
            continue
        authors = work.get("author_name") or []
        candidates.append(
            Candidate(
                book_id=book_id_from_openlibrary(key),
                title=title,
                discovery_source=f"openlibrary_{period}",
                author_name=authors[0] if authors else None,
                openlibrary_id=key.rsplit("/", 1)[-1],
                year=work.get("first_publish_year"),
                detail=f"trending/{period}",
                score=float(work.get("edition_count") or 0),
            )
        )
    return candidates


def parse_search_docs(payload: str | dict) -> list[dict[str, object]]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    return list(data.get("docs") or [])


def candidate_from_search(doc: dict[str, object], discovery_source: str) -> Candidate | None:
    key = str(doc.get("key") or "")
    title = str(doc.get("title") or "").strip()
    if not key or not title:
        return None
    authors = doc.get("author_name") or []
    year = doc.get("first_publish_year")
    return Candidate(
        book_id=book_id_from_openlibrary(key),
        title=title,
        discovery_source=discovery_source,
        author_name=authors[0] if isinstance(authors, list) and authors else None,
        openlibrary_id=key.rsplit("/", 1)[-1],
        year=int(year) if isinstance(year, int) else None,
        detail="search",
    )


def metadata_from_candidate(
    candidate: Candidate, payload: str | dict | None = None
) -> BookMetadata:
    """Строит метаданные из карточки trending/search."""
    work: dict[str, object] = {}
    if payload is not None:
        data = json.loads(payload) if isinstance(payload, str) else payload
        works = data.get("works") or data.get("docs") or []
        for item in works:
            if str(item.get("key", "")) in {
                candidate.openlibrary_id,
                f"/works/{candidate.openlibrary_id}",
            }:
                work = item
                break
    languages = work.get("language") or []
    language_code = None
    if isinstance(languages, list) and languages:
        language_code = LANGUAGE_MAP.get(str(languages[0]), str(languages[0]))
    subjects = work.get("subject") or []
    genres = tuple(str(subject) for subject in subjects[:5]) if isinstance(subjects, list) else ()
    year = candidate.year
    if year is None and isinstance(work.get("first_publish_year"), int):
        year = int(work["first_publish_year"])
    return BookMetadata(
        book_id=candidate.book_id,
        title=candidate.title,
        discovery_source=candidate.discovery_source,
        author_name=candidate.author_name,
        first_published_year=year,
        openlibrary_id=candidate.openlibrary_id,
        original_language=language_code,
        genres=genres,
        form=form_from_genres(genres),
    )


def year_category(first_published_year: int | None) -> str:
    return age_category(first_published_year)


class OpenLibraryCollector:
    """Клиент Open Library с тремя окнами трендов."""

    def __init__(self, client: HttpClient, source_id: str = "openlibrary") -> None:
        self.client = client
        self.stats = CollectorStats(source_id=source_id)

    async def trending(self, period: str = "daily") -> list[Candidate]:
        url = f"{OPENLIBRARY_BASE_URL}/trending/{period}.json"
        self.stats.record_request()
        response = await self.client.get_text(url)
        if not response.ok:
            self.stats.record_error(f"trending/{period}: статус {response.status}")
            return []
        try:
            return parse_trending(response.text, period)
        except (json.JSONDecodeError, ValueError) as error:
            self.stats.record_error(f"trending/{period}: {error}")
            return []

    async def search(self, title: str, limit: int = 1) -> list[Candidate]:
        url = (
            f"{OPENLIBRARY_BASE_URL}/search.json?title={quote(title)}"
            f"&limit={limit}&fields=key,title,author_name,first_publish_year"
        )
        self.stats.record_request()
        response = await self.client.get_text(url)
        if not response.ok:
            self.stats.record_error(f"search {title!r}: статус {response.status}")
            return []
        try:
            docs = parse_search_docs(response.text)
        except (json.JSONDecodeError, ValueError) as error:
            self.stats.record_error(f"search {title!r}: {error}")
            return []
        candidates = [candidate_from_search(doc, "openlibrary_search") for doc in docs]
        return [candidate for candidate in candidates if candidate is not None]
