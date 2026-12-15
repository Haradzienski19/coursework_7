"""Опциональная генерация карточек через локальную Ollama со строгой проверкой.

Модуль не обязателен для работы слоя: по умолчанию карточки собираются
детерминированно. Если Ollama недоступна или вернула некорректный ответ,
вызывающий код использует детерминированный вариант.
"""

from __future__ import annotations

import json
import logging

import httpx

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL
from src.expert.evidence import (
    CardSection,
    Claim,
    Evidence,
    WhyCard,
    validate_card,
)
from src.expert.models import BookContext

LOGGER = logging.getLogger(__name__)

ALLOWED_CONFIDENCE = {"high", "medium", "low"}


def _evidence_catalog(evidence_by_id: dict[str, Evidence]) -> list[dict[str, object]]:
    catalog: list[dict[str, object]] = []
    for evidence in evidence_by_id.values():
        catalog.append(
            {
                "fact_id": evidence.fact_id,
                "fact_type": evidence.fact_type,
                "statement": evidence.statement,
                "source_kind": evidence.source_kind,
                "source_url": evidence.source_url,
            }
        )
    return catalog


def _build_prompt(
    context: BookContext,
    deterministic: WhyCard,
    evidence_by_id: dict[str, Evidence],
) -> str:
    payload = {
        "book_id": context.profile.book_id,
        "title": context.profile.title,
        "as_of": deterministic.as_of,
        "stream": deterministic.stream,
        "evidence": _evidence_catalog(evidence_by_id),
        "deterministic_card": deterministic.to_dict(evidence_by_id),
    }
    schema = {
        "sections": [
            {
                "code": "what|why|opinions|audience",
                "title": "человекочитаемый заголовок",
                "claims": [
                    {"text": "утверждение", "evidence_ids": ["fact_id"], "confidence": "high"}
                ],
            }
        ]
    }
    return (
        "Ты литературный аналитик. Собери карточку книги «Почему» строго по фактам.\n"
        "Правила: каждое утверждение должно ссылаться на существующие evidence_ids; "
        "не выдумывай факты, награды, экранизации и ссылки; не добавляй новые book_id.\n"
        "Верни только JSON по схеме без пояснений.\n"
        f"Схема ответа: {json.dumps(schema, ensure_ascii=False)}\n"
        f"Данные: {json.dumps(payload, ensure_ascii=False)}"
    )


def _parse_card(
    raw: str,
    context: BookContext,
    deterministic: WhyCard,
    evidence_by_id: dict[str, Evidence],
) -> WhyCard | None:
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        LOGGER.warning("Ollama вернула не-JSON ответ, используется детерминированная карточка")
        return None
    if not isinstance(data, dict):
        return None

    sections: list[CardSection] = []
    raw_sections = data.get("sections")
    if not isinstance(raw_sections, list) or not raw_sections:
        return None
    for raw_section in raw_sections:
        if not isinstance(raw_section, dict):
            return None
        claims: list[Claim] = []
        for raw_claim in raw_section.get("claims") or []:
            if not isinstance(raw_claim, dict):
                return None
            text = str(raw_claim.get("text") or "").strip()
            evidence_ids = tuple(str(item) for item in raw_claim.get("evidence_ids") or [])
            confidence = str(raw_claim.get("confidence") or "high")
            if confidence not in ALLOWED_CONFIDENCE:
                confidence = "high"
            claims.append(Claim(text=text, evidence_ids=evidence_ids, confidence=confidence))
        code = str(raw_section.get("code") or "why")
        title = str(raw_section.get("title") or code)
        sections.append(CardSection(code=code, title=title, claims=tuple(claims)))

    card = WhyCard(
        book_id=context.profile.book_id,
        title=context.profile.title,
        as_of=deterministic.as_of,
        stream=deterministic.stream,
        sections=tuple(sections),
        coverage=deterministic.coverage,
    )
    valid, errors = validate_card(card, evidence_by_id)
    if not valid:
        LOGGER.warning("Карточка Ollama отклонена: %s", "; ".join(errors))
        return None
    return card


class OllamaGenerator:
    """Тонкий клиент Ollama с проверкой доступности и fallback на детерминизм."""

    def __init__(
        self,
        base_url: str = OLLAMA_BASE_URL,
        model: str = OLLAMA_MODEL,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds

    def available(self) -> bool:
        try:
            response = httpx.get(f"{self.base_url}/api/tags", timeout=5.0)
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    def generate(
        self,
        context: BookContext,
        deterministic: WhyCard,
        evidence_by_id: dict[str, Evidence],
    ) -> WhyCard | None:
        prompt = _build_prompt(context, deterministic, evidence_by_id)
        try:
            response = httpx.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "format": "json",
                },
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as error:
            LOGGER.warning("Ollama недоступна (%s), детерминированная карточка", error)
            return None
        raw = body.get("response") if isinstance(body, dict) else None
        if not isinstance(raw, str) or not raw.strip():
            return None
        return _parse_card(raw, context, deterministic, evidence_by_id)


def generate_card_with_fallback(
    generator: OllamaGenerator | None,
    context: BookContext,
    deterministic: WhyCard,
    evidence_by_id: dict[str, Evidence],
) -> tuple[WhyCard, bool]:
    """Возвращает карточку и признак использования LLM."""
    if generator is None:
        return deterministic, False
    candidate = generator.generate(context, deterministic, evidence_by_id)
    if candidate is None:
        return deterministic, False
    return candidate, True
