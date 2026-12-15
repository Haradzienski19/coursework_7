"""Экспертный слой «Почему» (триггеры, карточки, Ollama)."""

from __future__ import annotations

from src.expert.cards import build_card
from src.expert.config import DEFAULT_SETTINGS, ExpertSettings
from src.expert.contrast import ContrastResult, compare_reviews, log_odds_terms
from src.expert.evidence import Claim, Evidence, WhyCard, validate_card
from src.expert.service import (
    ExplainReport,
    build_contexts,
    explain_contexts,
    run_explanations,
    select_targets,
    write_report,
)
from src.expert.triggers import build_all_facts

__all__ = [
    "Claim",
    "ContrastResult",
    "DEFAULT_SETTINGS",
    "Evidence",
    "ExplainReport",
    "ExpertSettings",
    "WhyCard",
    "build_all_facts",
    "build_card",
    "build_contexts",
    "compare_reviews",
    "explain_contexts",
    "log_odds_terms",
    "run_explanations",
    "select_targets",
    "validate_card",
    "write_report",
]
