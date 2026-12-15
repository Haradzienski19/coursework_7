"""NLP-модули: очистка текста, метки, тональность, темы, мнения читателей."""

from src.nlp.opinions import BookOpinion, ReviewItem, analyze_reviews, review_text_hash
from src.nlp.service import (
    OpinionReport,
    OpinionTarget,
    analyze_opinions,
    collect_reviews,
    load_targets,
    run_opinions,
    write_report,
)

__all__ = [
    "BookOpinion",
    "OpinionReport",
    "OpinionTarget",
    "ReviewItem",
    "analyze_opinions",
    "analyze_reviews",
    "collect_reviews",
    "load_targets",
    "review_text_hash",
    "run_opinions",
    "write_report",
]
