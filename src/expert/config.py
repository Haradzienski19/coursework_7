"""Настройки экспертного слоя «Почему» с разумными значениями по умолчанию."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import (
    EXPERT_LLM_ENABLED,
    EXPERT_LLM_TIMEOUT_SECONDS,
    EXPERT_MAX_BOOKS,
    EXPERT_MAX_REVIEW_EXAMPLES,
    EXPERT_MIN_TERM_COUNT,
    EXPERT_REVIEW_SNIPPET_CHARS,
    EXPERT_TOP_TERMS,
)


@dataclass(frozen=True, slots=True)
class ExpertSettings:
    """Параметры отбора целей, контраста и генерации карточек."""

    max_books: int = EXPERT_MAX_BOOKS
    top_terms: int = EXPERT_TOP_TERMS
    min_term_count: int = EXPERT_MIN_TERM_COUNT
    max_review_examples: int = EXPERT_MAX_REVIEW_EXAMPLES
    review_snippet_chars: int = EXPERT_REVIEW_SNIPPET_CHARS
    use_llm: bool = EXPERT_LLM_ENABLED
    llm_timeout_seconds: float = EXPERT_LLM_TIMEOUT_SECONDS

    def to_dict(self) -> dict[str, object]:
        return {
            "max_books": self.max_books,
            "top_terms": self.top_terms,
            "min_term_count": self.min_term_count,
            "max_review_examples": self.max_review_examples,
            "review_snippet_chars": self.review_snippet_chars,
            "use_llm": self.use_llm,
        }


DEFAULT_SETTINGS = ExpertSettings()
