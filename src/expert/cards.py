"""Детерминированная сборка карточки «Почему» из фактов и контрастов."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from src.expert.contrast import ContrastResult
from src.expert.evidence import CardSection, Claim, Evidence, WhyCard
from src.expert.models import BookContext
from src.trends.classifier import stream_label

TRIGGER_TYPES = ("award", "anniversary", "nobel_context", "adaptation")


def _group(facts: Sequence[Evidence]) -> dict[str, list[Evidence]]:
    grouped: dict[str, list[Evidence]] = defaultdict(list)
    for fact in facts:
        grouped[fact.fact_type].append(fact)
    return grouped


def _first(facts: Sequence[Evidence], fact_type: str) -> Evidence | None:
    for fact in facts:
        if fact.fact_type == fact_type:
            return fact
    return None


def _dedupe_claims(claims: Sequence[Claim]) -> list[Claim]:
    """Убирает повторяющиеся утверждения, сохраняя порядок и первое вхождение."""
    seen: set[str] = set()
    result: list[Claim] = []
    for claim in claims:
        key = " ".join(claim.text.lower().split())
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(claim)
    return result


def _capitalize(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    return text[0].upper() + text[1:]


def _build_summary(context: BookContext, grouped: dict[str, list[Evidence]]) -> str:
    """Короткая выжимка сверху карточки: кто это и почему актуально.

    Выжимка не пересказывает дословно утверждения разделов: приоритет отдан
    сильнейшему сигналу (премия/юбилей/направление), затем метрике тренда и
    только в крайнем случае — сводке мнений.
    """
    profile = context.profile
    head = f"«{profile.title}»"
    if profile.author_name:
        head += f" — {profile.author_name}"
    if profile.first_published_year:
        head += f", {profile.first_published_year}"

    clause = ""
    for trigger_type in TRIGGER_TYPES:
        facts = grouped.get(trigger_type, [])
        if facts:
            clause = facts[0].statement
            break
    if not clause and grouped.get("direction"):
        clause = grouped["direction"][0].statement
    if not clause and context.features is not None:
        clause = f"растущий интерес (Z_30={context.features.z_score_30:.2f})"
    if not clause:
        opinion = _first(grouped.get("opinion", []), "opinion")
        if opinion is not None:
            clause = opinion.statement
    if not clause:
        return head + "."
    return f"{head}. {_capitalize(clause).rstrip('.')}."


def _metric_claim(context: BookContext, grouped: dict[str, list[Evidence]]) -> Claim | None:
    metric = _first(grouped.get("metric", []), "metric")
    trend = _first(grouped.get("trend_signal", []), "trend_signal")
    features = context.features
    evidence_ids: list[str] = []
    if metric is not None:
        evidence_ids.append(metric.fact_id)
    if trend is not None:
        evidence_ids.append(trend.fact_id)
    if not evidence_ids:
        return None
    if features is not None:
        text = (
            f"Интерес к книге подтверждён метриками: Z_30={features.z_score_30:.2f}, "
            f"A_7/30={features.accel_7_30:.2f}, persistence_30={features.persistence_30:.2f}."
        )
    elif context.trend is not None:
        text = (
            f"Интерес к книге подтверждён витриной трендов: score={context.trend.score:.2f}, "
            f"Z_30={context.trend.z_score_30:.2f}, A_7/30={context.trend.accel_7_30:.2f}."
        )
    else:
        return None
    if context.trend is not None:
        text += f" Поток: «{stream_label(context.trend.stream)}»."
    return Claim(text=text, evidence_ids=tuple(evidence_ids))


def _opinion_claim(grouped: dict[str, list[Evidence]]) -> Claim | None:
    opinion = _first(grouped.get("opinion", []), "opinion")
    if opinion is None:
        return None
    return Claim(text=opinion.statement, evidence_ids=(opinion.fact_id,))


def _audience_claim(
    context: BookContext,
    grouped: dict[str, list[Evidence]],
) -> Claim | None:
    directions = grouped.get("direction", [])
    positive_theme = None
    for fact in grouped.get("theme", []):
        if fact.payload.get("polarity") == "positive":
            positive_theme = fact
            break
    if positive_theme is None and grouped.get("theme"):
        positive_theme = grouped["theme"][0]
    opinion = _first(grouped.get("opinion", []), "opinion")

    parts: list[str] = []
    evidence_ids: list[str] = []
    if directions:
        labels = [
            str(fact.payload.get("label")) for fact in directions[:2] if fact.payload.get("label")
        ]
        if labels:
            parts.append("направления " + ", ".join(labels))
        evidence_ids.extend(fact.fact_id for fact in directions[:2])
    if positive_theme is not None:
        parts.append("темы, которые хвалят читатели")
        evidence_ids.append(positive_theme.fact_id)
    if opinion is not None:
        evidence_ids.append(opinion.fact_id)
    if not evidence_ids:
        return None
    text = (
        "Кому может подойти: читателям, которым близки "
        + " и ".join(parts)
        + ". Это аналитическая гипотеза, а не факт из источника."
    )
    return Claim(text=text, evidence_ids=tuple(evidence_ids), confidence="low")


def build_card(
    context: BookContext,
    facts: Sequence[Evidence],
    contrast: ContrastResult | None = None,
    as_of: int | None = None,
) -> WhyCard:
    """Собирает разделы карточки и проверяет наличие доказательств."""
    grouped = _group(facts)
    sections: list[CardSection] = []

    metadata = _first(grouped.get("metadata", []), "metadata")
    if metadata is not None:
        sections.append(
            CardSection(
                code="what",
                title="Что за книга",
                claims=(Claim(text=metadata.statement, evidence_ids=(metadata.fact_id,)),),
            )
        )

    why_claims: list[Claim] = []
    metric_claim = _metric_claim(context, grouped)
    if metric_claim is not None:
        why_claims.append(metric_claim)
    for trigger_type in TRIGGER_TYPES:
        for fact in grouped.get(trigger_type, []):
            why_claims.append(
                Claim(text=fact.statement, evidence_ids=(fact.fact_id,), confidence="high")
            )
    for fact in grouped.get("direction", []):
        why_claims.append(Claim(text=fact.statement, evidence_ids=(fact.fact_id,)))
    why_claims = _dedupe_claims(why_claims)
    if why_claims:
        sections.append(
            CardSection(code="why", title="Почему актуальна сегодня", claims=tuple(why_claims))
        )

    opinion_claims: list[Claim] = []
    opinion_claim = _opinion_claim(grouped)
    if opinion_claim is not None:
        opinion_claims.append(opinion_claim)
    for fact in grouped.get("theme", []) + grouped.get("topic", []):
        opinion_claims.append(Claim(text=fact.statement, evidence_ids=(fact.fact_id,)))
    for fact in grouped.get("contrast", []):
        opinion_claims.append(Claim(text=fact.statement, evidence_ids=(fact.fact_id,)))
    for fact in grouped.get("review_example", []):
        opinion_claims.append(
            Claim(text=fact.statement, evidence_ids=(fact.fact_id,), confidence="medium")
        )
    opinion_claims = _dedupe_claims(opinion_claims)
    if opinion_claims:
        sections.append(
            CardSection(code="opinions", title="Что хвалят и ругают", claims=tuple(opinion_claims))
        )

    audience = _audience_claim(context, grouped)
    if audience is not None:
        sections.append(CardSection(code="audience", title="Кому читать", claims=(audience,)))

    trigger_count = sum(len(grouped.get(trigger_type, [])) for trigger_type in TRIGGER_TYPES)
    coverage: dict[str, object] = {
        "opinions": context.opinion is not None and context.opinion.reviews_total > 0,
        "reviews": context.opinion.reviews_total if context.opinion else 0,
        "external_triggers": trigger_count,
        "directions": len(grouped.get("direction", [])),
        "contrast_terms": (
            len(contrast.book_vs_background)
            + len(contrast.praise_terms)
            + len(contrast.criticism_terms)
            if contrast is not None
            else 0
        ),
        "contrast_note": contrast.coverage_note
        if contrast is not None
        else "контраст не рассчитывался",
        "opinion_note": context.opinion.coverage_note if context.opinion else None,
    }
    return WhyCard(
        book_id=context.profile.book_id,
        title=context.profile.title,
        as_of=as_of
        if as_of is not None
        else (
            context.trend.as_of
            if context.trend
            else (context.opinion.as_of if context.opinion else 0)
        ),
        stream=context.trend.stream if context.trend else None,
        sections=tuple(sections),
        coverage=coverage,
        summary=_build_summary(context, grouped),
    )
