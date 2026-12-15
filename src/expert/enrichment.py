"""Опциональное обогащение фактов из Wikidata (экранизации, P144)."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from urllib.parse import urlencode

from src.collectors.base import HttpClient
from src.collectors.wikidata import (
    SPARQL_HEADERS,
    binding_value,
    parse_year,
    qid_from_uri,
    sparql_rows,
)
from src.config import WIKIDATA_ENDPOINT
from src.expert.models import AdaptationInfo

LOGGER = logging.getLogger(__name__)

ADAPTATION_BATCH_SIZE = 50


def adaptation_query(qids: Sequence[str]) -> str:
    values = " ".join(f"wd:{qid}" for qid in qids)
    return f"""
SELECT ?book ?film ?filmLabel ?date WHERE {{
  VALUES ?book {{ {values} }}
  ?film wdt:P144 ?book .
  OPTIONAL {{ ?film wdt:P577 ?date . }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "ru,en". }}
}}
LIMIT 1000
"""


async def fetch_adaptations(
    client: HttpClient,
    qid_to_book_id: Mapping[str, str],
    batch_size: int = ADAPTATION_BATCH_SIZE,
) -> dict[str, list[AdaptationInfo]]:
    """Возвращает экранизации по QID книг; при сбое источник мягко пропускается."""
    result: dict[str, list[AdaptationInfo]] = {}
    qids = [qid for qid in qid_to_book_id if qid]
    for start in range(0, len(qids), batch_size):
        batch = qids[start : start + batch_size]
        query = adaptation_query(batch)
        response = await client.post_text(
            WIKIDATA_ENDPOINT,
            data=urlencode({"query": query}),
            headers=SPARQL_HEADERS,
        )
        if not response.ok:
            LOGGER.warning(
                "Wikidata P144 недоступна (статус %s), обогащение пропущено", response.status
            )
            continue
        try:
            rows = sparql_rows(response.text)
        except (ValueError, TypeError) as error:
            LOGGER.warning("Не удалось разобрать ответ Wikidata P144: %s", error)
            continue

        seen: set[tuple[str, str]] = set()
        for row in rows:
            book_qid = qid_from_uri(binding_value(row, "book"))
            film_qid = qid_from_uri(binding_value(row, "film"))
            if not book_qid or not film_qid:
                continue
            book_id = qid_to_book_id.get(book_qid)
            if not book_id:
                continue
            key = (book_id, film_qid)
            if key in seen:
                continue
            seen.add(key)
            result.setdefault(book_id, []).append(
                AdaptationInfo(
                    book_id=book_id,
                    film_qid=film_qid,
                    film_label=binding_value(row, "filmLabel") or film_qid,
                    year=parse_year(binding_value(row, "date")),
                )
            )
    return result
