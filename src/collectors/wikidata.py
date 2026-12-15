"""Wikidata: SPARQL-запросы, метаданные книг и разрешение сущностей."""

from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from datetime import date
from urllib.parse import unquote, urlencode

from src.collectors.base import HttpClient
from src.collectors.models import BookMetadata, Candidate, CollectorStats
from src.config import (
    WIKIDATA_API_URL,
    WIKIDATA_BATCH_SIZE,
    WIKIDATA_ENDPOINT,
    WIKIDATA_RUSSIAN_LANGUAGE_QID,
    WIKIDATA_USER_AGENT,
)
from src.olap.transform import book_id_from_wikidata, form_from_genres
from src.utils.urls import clean_label, normalize_url

LOGGER = logging.getLogger(__name__)

SPARQL_HEADERS = {
    "Accept": "application/sparql-results+json",
    "Content-Type": "application/x-www-form-urlencoded",
    "User-Agent": WIKIDATA_USER_AGENT,
}

LITERARY_TYPES = (
    "Q571",  # book
    "Q7725634",  # literary work
    "Q47461344",  # written work
    "Q8261",  # novel
    "Q49084",  # short story
    "Q1210630",  # poetry collection
)

WIKI_PROJECTS = {
    "ru": "ru.wikipedia.org",
    "en": "en.wikipedia.org",
    "ja": "ja.wikipedia.org",
    "es": "es.wikipedia.org",
    "fr": "fr.wikipedia.org",
    "de": "de.wikipedia.org",
}


def qid_from_uri(uri: str | None) -> str | None:
    if not uri:
        return None
    return uri.rstrip("/").rsplit("/", 1)[-1]


def binding_value(binding: dict[str, dict[str, str]], key: str) -> str | None:
    entry = binding.get(key)
    return entry.get("value") if entry else None


def parse_year(value: str | None) -> int | None:
    """Извлекает год из значения Wikidata (в том числе из ISO-даты)."""
    if not value:
        return None
    match = re.search(r"(\d{4})", value)
    return int(match.group(1)) if match else None


def plausible_year(year: int | None, today: date | None = None) -> int | None:
    """Отсекает невозможные будущие годы публикации."""
    if year is None:
        return None
    current = (today or date.today()).year
    return year if year <= current + 1 else None


def sitelink_title(value: str | None) -> str | None:
    """Преобразует URL статьи из SPARQL в заголовок для Pageviews."""
    if not value:
        return None
    if "/wiki/" in value:
        value = value.split("/wiki/", 1)[-1]
        value = unquote(value)
    return value.replace("_", " ").strip() or None


def sparql_rows(payload: str | dict) -> list[dict[str, dict[str, str]]]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    return ((data.get("results") or {}).get("bindings")) or []


def metadata_query(qids: list[str]) -> str:
    values = " ".join(f"wd:{qid}" for qid in qids)
    return f"""
SELECT ?work ?workLabel ?author ?authorLabel ?countryLabel ?date ?inception ?genreLabel
       ?awardLabel ?languageLabel
       ?ruTitle ?enTitle ?jaTitle ?esTitle ?frTitle ?deTitle
WHERE {{
  VALUES ?work {{ {values} }}
  OPTIONAL {{ ?work wdt:P50 ?author .
             OPTIONAL {{ ?author wdt:P27 ?country . }} }}
  OPTIONAL {{ ?work wdt:P577 ?date . }}
  OPTIONAL {{ ?work wdt:P571 ?inception . }}
  OPTIONAL {{ ?work wdt:P136 ?genre . }}
  OPTIONAL {{ ?work wdt:P166 ?award . }}
  OPTIONAL {{ ?work wdt:P407 ?language . }}
  OPTIONAL {{ ?ruTitle schema:about ?work ; schema:isPartOf <https://ru.wikipedia.org/> . }}
  OPTIONAL {{ ?enTitle schema:about ?work ; schema:isPartOf <https://en.wikipedia.org/> . }}
  OPTIONAL {{ ?jaTitle schema:about ?work ; schema:isPartOf <https://ja.wikipedia.org/> . }}
  OPTIONAL {{ ?esTitle schema:about ?work ; schema:isPartOf <https://es.wikipedia.org/> . }}
  OPTIONAL {{ ?frTitle schema:about ?work ; schema:isPartOf <https://fr.wikipedia.org/> . }}
  OPTIONAL {{ ?deTitle schema:about ?work ; schema:isPartOf <https://de.wikipedia.org/> . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ru,en". }}
}}
LIMIT 10000
"""


def works_by_year_query(year: int, limit: int = 400) -> str:
    """Книги одного года: узкий диапазон дат выполняется Wikidata быстро."""
    return f"""
SELECT ?work ?workLabel ?date WHERE {{
  ?work wdt:P31 wd:Q571; wdt:P577 ?date.
  FILTER(?date >= "{year}-01-01"^^xsd:dateTime && ?date < "{year + 1}-01-01"^^xsd:dateTime)
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ru,en". }}
}}
LIMIT {limit}
"""


SITELINK_TYPES = ("Q7725634", "Q47461344", "Q49084", "Q1210630")


def works_with_sitelinks_query(project_domain: str, type_qid: str, limit: int = 400) -> str:
    """Литературные произведения с статьёй в указанной Википедии (только QID)."""
    return f"""
SELECT DISTINCT ?work WHERE {{
  ?work wdt:P31 wd:{type_qid}.
  ?article schema:about ?work; schema:isPartOf <{project_domain}>.
}}
LIMIT {limit}
"""


def russian_works_query(project_domain: str, limit: int = 400) -> str:
    """Произведения с языком оригинала/труда «русский» и статьёй в Википедии.

    Это отдельный канал пополнения русскоязычного сегмента: запрос отбирает
    именно русскоязычные произведения (P407/P364 = Q7737), а не переводы,
    получившие статью в русском разделе.
    """
    return f"""
SELECT DISTINCT ?work WHERE {{
  VALUES ?type {{ wd:Q7725634 wd:Q47461344 wd:Q8261 wd:Q49084 wd:Q1210630 }}
  ?work wdt:P31 ?type.
  {{ ?work wdt:P407 wd:{WIKIDATA_RUSSIAN_LANGUAGE_QID}. }}
  UNION
  {{ ?work wdt:P364 wd:{WIKIDATA_RUSSIAN_LANGUAGE_QID}. }}
  ?article schema:about ?work; schema:isPartOf <{project_domain}>.
}}
LIMIT {limit}
"""


def recent_works_with_sitelinks_query(
    project_domain: str, since: str = "2015-01-01", limit: int = 400
) -> str:
    """Свежие книги с датой публикации и статьёй в указанной Википедии."""
    return f"""
SELECT DISTINCT ?work WHERE {{
  VALUES ?type {{ wd:Q571 wd:Q7725634 }}
  ?work wdt:P31 ?type; wdt:P577 ?date.
  FILTER(?date >= "{since}"^^xsd:dateTime)
  ?article schema:about ?work; schema:isPartOf <{project_domain}>.
}}
LIMIT {limit}
"""


def works_by_authors_query(author_qids: list[str], limit: int = 1000) -> str:
    values = " ".join(f"wd:{qid}" for qid in author_qids)
    return f"""
SELECT DISTINCT ?work ?workLabel ?author ?authorLabel ?date WHERE {{
  VALUES ?author {{ {values} }}
  ?work wdt:P50 ?author .
  OPTIONAL {{ ?work wdt:P577 ?date . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ru,en". }}
}}
LIMIT {limit}
"""


def literary_filter_query(qids: list[str]) -> str:
    values = " ".join(f"wd:{qid}" for qid in qids)
    types = " ".join(f"wd:{qid}" for qid in LITERARY_TYPES)
    return f"""
SELECT DISTINCT ?work WHERE {{
  VALUES ?work {{ {values} }}
  VALUES ?type {{ {types} }}
  {{ ?work wdt:P31 ?type . }}
  UNION
  {{ ?work wdt:P31/wdt:P279* wd:Q7725634 . }}
}}
"""


def parse_metadata(payload: str | dict, discovery_source: str) -> list[BookMetadata]:
    """Склеивает плоские SPARQL-строки в книги (жанры/премии — списки)."""
    grouped: dict[str, dict[str, object]] = {}
    for row in sparql_rows(payload):
        qid = qid_from_uri(binding_value(row, "work"))
        if not qid:
            continue
        entry = grouped.setdefault(
            qid,
            {
                "title": clean_label(binding_value(row, "workLabel"), qid) or qid,
                "author_qid": None,
                "author_name": None,
                "country": None,
                "year": None,
                "inception": None,
                "genres": set(),
                "awards": set(),
                "language": None,
                "sitelinks": {},
            },
        )
        author = qid_from_uri(binding_value(row, "author"))
        if author and not entry["author_qid"]:
            entry["author_qid"] = author
            entry["author_name"] = clean_label(binding_value(row, "authorLabel"))
        country = clean_label(binding_value(row, "countryLabel"))
        if country and not entry["country"]:
            entry["country"] = country
        year = plausible_year(parse_year(binding_value(row, "date")))
        if year and not entry["year"]:
            entry["year"] = year
        inception = plausible_year(parse_year(binding_value(row, "inception")))
        if inception and not entry["inception"]:
            entry["inception"] = inception
        genre = clean_label(binding_value(row, "genreLabel"))
        if genre:
            entry["genres"].add(genre)  # type: ignore[union-attr]
        award = clean_label(binding_value(row, "awardLabel"))
        if award:
            entry["awards"].add(award)  # type: ignore[union-attr]
        language = clean_label(binding_value(row, "languageLabel"))
        if language and not entry["language"]:
            entry["language"] = language
        sitelinks: dict[str, str] = entry["sitelinks"]  # type: ignore[assignment]
        for code in WIKI_PROJECTS:
            title = sitelink_title(binding_value(row, f"{code}Title"))
            if title and code not in sitelinks:
                sitelinks[code] = title

    results: list[BookMetadata] = []
    for qid, entry in grouped.items():
        genres = tuple(sorted(entry["genres"]))  # type: ignore[arg-type]
        awards = tuple(sorted(entry["awards"]))  # type: ignore[arg-type]
        sitelinks = dict(entry["sitelinks"])  # type: ignore[arg-type]
        known_years = [year for year in (entry["year"], entry["inception"]) if year is not None]
        publication_year = entry["year"]
        inception_year = entry["inception"]
        if publication_year is not None and (
            inception_year is None or publication_year <= inception_year
        ):
            year_basis = "publication"
        elif inception_year is not None:
            year_basis = "inception"
        else:
            year_basis = "unknown"
        results.append(
            BookMetadata(
                book_id=book_id_from_wikidata(qid),
                title=str(entry["title"]),
                discovery_source=discovery_source,
                author_id=(f"wd:{entry['author_qid']}" if entry["author_qid"] else None),
                author_name=entry["author_name"],  # type: ignore[arg-type]
                author_country=entry["country"],  # type: ignore[arg-type]
                first_published_year=min(known_years) if known_years else None,
                inception_year=inception_year,  # type: ignore[arg-type]
                year_basis=year_basis,
                wikidata_id=qid,
                wikipedia_url_ru=normalize_url(
                    f"https://ru.wikipedia.org/wiki/{sitelinks['ru'].replace(' ', '_')}"
                    if "ru" in sitelinks
                    else None
                ),
                wikipedia_url_en=normalize_url(
                    f"https://en.wikipedia.org/wiki/{sitelinks['en'].replace(' ', '_')}"
                    if "en" in sitelinks
                    else None
                ),
                original_language=entry["language"],  # type: ignore[arg-type]
                genres=genres,
                form=form_from_genres(genres),
                awards=awards,
                sitelinks=sitelinks,
            )
        )
    return results


def parse_candidates(payload: str | dict, discovery_source: str) -> list[Candidate]:
    grouped: dict[str, Candidate] = {}
    for row in sparql_rows(payload):
        qid = qid_from_uri(binding_value(row, "work"))
        if not qid:
            continue
        candidate = Candidate(
            book_id=book_id_from_wikidata(qid),
            title=clean_label(binding_value(row, "workLabel"), qid) or qid,
            discovery_source=discovery_source,
            author_name=clean_label(binding_value(row, "authorLabel")),
            wikidata_id=qid,
            year=plausible_year(parse_year(binding_value(row, "date"))),
        )
        if qid not in grouped:
            grouped[qid] = candidate
    return list(grouped.values())


def parse_qid_list(payload: str | dict) -> set[str]:
    return {
        qid for row in sparql_rows(payload) if (qid := qid_from_uri(binding_value(row, "work")))
    }


def parse_search_entity(payload: str | dict) -> str | None:
    data = json.loads(payload) if isinstance(payload, str) else payload
    results = data.get("search") or []
    return results[0].get("id") if results else None


class WikidataCollector:
    """SPARQL-клиент с батчингом и статусом источника."""

    def __init__(self, client: HttpClient, source_id: str = "wikidata") -> None:
        self.client = client
        self.stats = CollectorStats(source_id=source_id)

    async def _sparql(self, query: str) -> list[dict[str, dict[str, str]]]:
        self.stats.record_request()
        response = await self.client.post_text(
            WIKIDATA_ENDPOINT,
            data=urlencode({"query": query}),
            headers=SPARQL_HEADERS,
        )
        if not response.ok:
            self.stats.record_error(f"SPARQL статус {response.status}")
            return []
        try:
            return sparql_rows(response.text)
        except (json.JSONDecodeError, ValueError) as error:
            self.stats.record_error(f"SPARQL разбор: {error}")
            return []

    async def fetch_metadata(self, qids: list[str], discovery_source: str) -> list[BookMetadata]:
        collected: list[BookMetadata] = []
        unique = list(dict.fromkeys(qid for qid in qids if qid))
        for start in range(0, len(unique), WIKIDATA_BATCH_SIZE):
            batch = unique[start : start + WIKIDATA_BATCH_SIZE]
            rows = await self._sparql(metadata_query(batch))
            payload = {"results": {"bindings": rows}}
            collected.extend(parse_metadata(payload, discovery_source))
        return collected

    async def recent_works(
        self, published_after: str = "2015-01-01", limit: int = 1500
    ) -> list[Candidate]:
        start_year = parse_year(published_after) or (date.today().year - 5)
        current_year = date.today().year
        collected: dict[str, Candidate] = {}
        for year in range(current_year, start_year - 1, -1):
            rows = await self._sparql(works_by_year_query(year))
            for candidate in parse_candidates({"results": {"bindings": rows}}, "wikidata_recent"):
                collected.setdefault(candidate.book_id, candidate)
            if len(collected) >= limit:
                break
        return list(collected.values())[:limit]

    async def works_with_sitelinks(
        self,
        project_domain: str,
        discovery_source: str,
        type_qid: str,
        limit: int = 400,
    ) -> list[Candidate]:
        rows = await self._sparql(works_with_sitelinks_query(project_domain, type_qid, limit))
        return parse_candidates({"results": {"bindings": rows}}, discovery_source)

    async def russian_works_with_sitelinks(
        self,
        project_domain: str,
        discovery_source: str,
        limit: int = 400,
    ) -> list[Candidate]:
        rows = await self._sparql(russian_works_query(project_domain, limit))
        return parse_candidates({"results": {"bindings": rows}}, discovery_source)

    async def recent_works_with_sitelinks(
        self,
        project_domain: str,
        discovery_source: str,
        since: str = "2015-01-01",
        limit: int = 400,
    ) -> list[Candidate]:
        rows = await self._sparql(recent_works_with_sitelinks_query(project_domain, since, limit))
        return parse_candidates({"results": {"bindings": rows}}, discovery_source)

    async def works_by_authors(self, author_qids: list[str], limit: int = 1000) -> list[Candidate]:
        collected: list[Candidate] = []
        unique = list(dict.fromkeys(qid for qid in author_qids if qid))
        for start in range(0, len(unique), WIKIDATA_BATCH_SIZE):
            batch = unique[start : start + WIKIDATA_BATCH_SIZE]
            rows = await self._sparql(works_by_authors_query(batch, limit))
            collected.extend(parse_candidates({"results": {"bindings": rows}}, "nobel"))
        return collected

    async def filter_literary(self, qids: list[str]) -> set[str]:
        accepted: set[str] = set()
        unique = list(dict.fromkeys(qid for qid in qids if qid))
        for start in range(0, len(unique), WIKIDATA_BATCH_SIZE):
            batch = unique[start : start + WIKIDATA_BATCH_SIZE]
            rows = await self._sparql(literary_filter_query(batch))
            accepted.update(parse_qid_list({"results": {"bindings": rows}}))
        return accepted

    async def search_entity(self, query: str, language: str = "ru") -> str | None:
        params = urlencode(
            {
                "action": "wbsearchentities",
                "format": "json",
                "language": language,
                "uselang": language,
                "limit": "1",
                "type": "item",
                "search": query,
            }
        )
        self.stats.record_request()
        response = await self.client.get_text(
            f"{WIKIDATA_API_URL}?{params}",
            headers={"User-Agent": WIKIDATA_USER_AGENT},
        )
        if not response.ok:
            self.stats.record_error(f"wbsearchentities статус {response.status}")
            return None
        try:
            return parse_search_entity(response.text)
        except (json.JSONDecodeError, ValueError, IndexError):
            return None


def candidates_by_source(candidates: list[Candidate]) -> dict[str, list[Candidate]]:
    grouped: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        grouped[candidate.discovery_source].append(candidate)
    return dict(grouped)
