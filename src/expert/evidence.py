"""Доказательства, утверждения и карточка «Почему» с валидацией."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from src.utils.urls import is_valid_http_url

CARD_SCHEMA_VERSION = 1
EXTERNAL_SOURCE_KINDS = frozenset({"external", "review"})
DISCLAIMER = (
    "Аналитическая гипотеза, собранная по открытым данным. Каждое утверждение "
    "сопровождается ссылкой на источник или внутреннюю метрику."
)

# Человекочитаемые подписи внутренних витрин: сырые имена таблиц не показываются
# на каждой строке, а остаются в ``source_ref`` для подсказки/свёртки.
SOURCE_LABELS: dict[str, str] = {
    "mart_book_trend": "витрина трендов",
    "mart_book_opinion": "мнения читателей",
    "mart_book_explain": "карточка «Почему»",
    "mart_direction_trend": "витрина направлений",
    "fact_interest_daily": "ежедневные просмотры",
    "review_raw": "отзывы читателей",
    "dim_book": "карточка книги",
    "cluster": "кластеры ниш",
}


def humanize_source(name: str | None) -> str | None:
    """Заменяет техническое имя витрины на понятную подпись."""
    if not name:
        return name
    return SOURCE_LABELS.get(name, name)


def stable_fact_id(book_id: str, fact_type: str, key: str) -> str:
    """Возвращает детерминированный идентификатор факта."""
    raw = f"{book_id}|{fact_type}|{key}"
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return f"{fact_type}:{book_id}:{digest}"


def _is_http_url(value: str | None) -> bool:
    return is_valid_http_url(value)


@dataclass(frozen=True, slots=True)
class Evidence:
    """Один проверяемый факт с провенансом."""

    fact_id: str
    book_id: str
    fact_type: str
    statement: str
    source_kind: str
    source_name: str | None = None
    source_url: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0

    @property
    def is_external(self) -> bool:
        return self.source_kind in EXTERNAL_SOURCE_KINDS

    def to_row(self, run_id: str) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "book_id": self.book_id,
            "fact_id": self.fact_id,
            "fact_type": self.fact_type,
            "statement": self.statement,
            "source_kind": self.source_kind,
            "source_name": self.source_name,
            "source_url": self.source_url,
            "payload_json": json.dumps(self.payload, ensure_ascii=False, sort_keys=True),
            "confidence": self.confidence,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "fact_type": self.fact_type,
            "statement": self.statement,
            "source_kind": self.source_kind,
            "source_name": humanize_source(self.source_name),
            "source_ref": self.source_name,
            "source_url": self.source_url,
        }


@dataclass(frozen=True, slots=True)
class Claim:
    """Утверждение карточки, опирающееся на один или несколько фактов."""

    text: str
    evidence_ids: tuple[str, ...]
    confidence: str = "high"

    def to_dict(self, evidence_by_id: dict[str, Evidence]) -> dict[str, Any]:
        return {
            "text": self.text,
            "confidence": self.confidence,
            "evidence": [
                evidence_by_id[fact_id].summary()
                for fact_id in self.evidence_ids
                if fact_id in evidence_by_id
            ],
        }


@dataclass(frozen=True, slots=True)
class CardSection:
    """Раздел карточки: что за книга, почему, мнения, кому читать."""

    code: str
    title: str
    claims: tuple[Claim, ...]


@dataclass(frozen=True, slots=True)
class WhyCard:
    """Структурированная карточка «Почему»."""

    book_id: str
    title: str
    as_of: int
    stream: str | None
    sections: tuple[CardSection, ...]
    disclaimer: str = DISCLAIMER
    coverage: dict[str, Any] = field(default_factory=dict)
    summary: str = ""
    schema_version: int = CARD_SCHEMA_VERSION

    def claims(self) -> list[Claim]:
        return [claim for section in self.sections for claim in section.claims]

    def claims_total(self) -> int:
        return len(self.claims())

    def sources(self, evidence_by_id: dict[str, Evidence]) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        seen: set[tuple[str, str | None]] = set()
        for claim in self.claims():
            for fact_id in claim.evidence_ids:
                evidence = evidence_by_id.get(fact_id)
                if evidence is None or not evidence.source_url:
                    continue
                key = (evidence.source_url, evidence.source_name)
                if key in seen:
                    continue
                seen.add(key)
                sources.append(
                    {
                        "id": f"source-{len(sources) + 1}",
                        "name": evidence.source_name or evidence.source_kind,
                        "url": evidence.source_url,
                    }
                )
        return sources

    def to_dict(self, evidence_by_id: dict[str, Evidence]) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "book_id": self.book_id,
            "title": self.title,
            "as_of": self.as_of,
            "stream": self.stream,
            "summary": self.summary,
            "sections": [
                {
                    "code": section.code,
                    "title": section.title,
                    "claims": [claim.to_dict(evidence_by_id) for claim in section.claims],
                }
                for section in self.sections
            ],
            "sources": self.sources(evidence_by_id),
            "disclaimer": self.disclaimer,
            "coverage": self.coverage,
        }


def validate_card(
    card: WhyCard,
    evidence_by_id: dict[str, Evidence],
    require_external_source: bool = True,
) -> tuple[bool, list[str]]:
    """Проверяет, что каждое утверждение опирается на существующий факт."""
    errors: list[str] = []
    external_found = False
    if not card.sections:
        errors.append("карточка не содержит разделов")
    for section in card.sections:
        if not section.claims:
            errors.append(f"раздел {section.code} не содержит утверждений")
        for claim in section.claims:
            if not claim.text.strip():
                errors.append(f"раздел {section.code}: пустое утверждение")
            if not claim.evidence_ids:
                errors.append(f"раздел {section.code}: утверждение без доказательств")
            if claim.confidence not in {"high", "medium", "low"}:
                errors.append(f"раздел {section.code}: неизвестная уверенность {claim.confidence}")
            for fact_id in claim.evidence_ids:
                evidence = evidence_by_id.get(fact_id)
                if evidence is None:
                    errors.append(f"неизвестный факт {fact_id}")
                    continue
                if evidence.book_id != card.book_id:
                    errors.append(f"факт {fact_id} относится к другой книге")
                if evidence.is_external:
                    external_found = True
                    if not _is_http_url(evidence.source_url):
                        errors.append(f"внешний факт {fact_id} без корректной ссылки")
    if require_external_source and not external_found:
        errors.append("карточка не содержит внешней ссылки")
    return not errors, errors


def serialize_card_sources(sources: Sequence[dict[str, Any]]) -> str:
    return json.dumps(list(sources), ensure_ascii=False)


def serialize_verification(errors: Sequence[str]) -> str:
    return json.dumps({"errors": list(errors)}, ensure_ascii=False)
