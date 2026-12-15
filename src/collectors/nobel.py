"""NobelPrize.org API: лауреаты по литературе."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from urllib.parse import urlencode

from src.collectors.base import HttpClient
from src.collectors.models import CollectorStats
from src.config import NOBEL_API_URL

LOGGER = logging.getLogger(__name__)

LITERATURE_MARKERS = ("literature", "литература")


@dataclass(frozen=True, slots=True)
class NobelLaureate:
    name: str
    year: int
    motivation: str
    wikidata_id: str | None
    country: str | None


def _localized(value: object, language: str = "en") -> str:
    if isinstance(value, dict):
        for key in (language, "en", "ru", "se"):
            if value.get(key):
                return str(value[key])
        return str(next(iter(value.values()), "")) if value else ""
    return str(value or "")


def is_literature_prize(prize: dict[str, object]) -> bool:
    category = _localized(prize.get("category")).lower()
    return any(marker in category for marker in LITERATURE_MARKERS)


def parse_laureates(payload: str | dict) -> list[NobelLaureate]:
    data = json.loads(payload) if isinstance(payload, str) else payload
    laureates: list[NobelLaureate] = []
    for entry in data.get("laureates") or []:
        prizes = entry.get("nobelPrizes") or []
        literature = [prize for prize in prizes if is_literature_prize(prize)]
        if not literature:
            continue
        prize = literature[0]
        year_raw = prize.get("awardYear") or "0"
        year = int(str(year_raw)) if str(year_raw).isdigit() else 0
        wikidata = entry.get("wikidata") or {}
        wikidata_id = wikidata.get("id") if isinstance(wikidata, dict) else None
        birth = entry.get("birth") or {}
        country = None
        if isinstance(birth, dict):
            place = birth.get("place") or {}
            if isinstance(place, dict):
                country = _localized(place.get("country"))
        laureates.append(
            NobelLaureate(
                name=_localized(entry.get("knownName")) or _localized(entry.get("fullName")),
                year=year,
                motivation=_localized(prize.get("motivation")),
                wikidata_id=wikidata_id,
                country=country,
            )
        )
    return laureates


class NobelCollector:
    """Клиент Nobel API с фильтром по категории «Литература»."""

    def __init__(self, client: HttpClient, source_id: str = "nobel") -> None:
        self.client = client
        self.stats = CollectorStats(source_id=source_id)

    async def laureates(self, limit: int = 200) -> list[NobelLaureate]:
        query = urlencode(
            {
                "limit": limit,
                "nobelPrizeCategory": "lit",
                "format": "json",
            }
        )
        self.stats.record_request()
        response = await self.client.get_text(f"{NOBEL_API_URL}/laureates?{query}")
        if not response.ok:
            self.stats.record_error(f"laureates: статус {response.status}")
            return []
        try:
            return parse_laureates(response.text)
        except (json.JSONDecodeError, ValueError) as error:
            self.stats.record_error(f"laureates: {error}")
            return []
