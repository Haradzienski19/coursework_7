"""Чистка карточки «Почему»: подписи источников, языки контрастных слов."""

from __future__ import annotations

from src.expert.contrast import ContrastTerm, term_language
from src.expert.evidence import Evidence, humanize_source


def test_humanize_source_maps_internal_marts() -> None:
    assert humanize_source("mart_book_opinion") == "мнения читателей"
    assert humanize_source("review_raw") == "отзывы читателей"
    assert humanize_source("mart_book_trend") == "витрина трендов"
    assert humanize_source("Wikidata") == "Wikidata"
    assert humanize_source(None) is None


def test_evidence_summary_keeps_raw_ref_but_shows_human_label() -> None:
    evidence = Evidence(
        fact_id="opinion:b1:1",
        book_id="b1",
        fact_type="opinion",
        statement="Отзывов: 5",
        source_kind="internal",
        source_name="mart_book_opinion",
    )
    summary = evidence.summary()
    assert summary["source_name"] == "мнения читателей"
    assert summary["source_ref"] == "mart_book_opinion"


def test_contrast_term_language_split() -> None:
    assert term_language("атмосфера") == "ru"
    assert term_language("atmospheric") == "en"
    term = ContrastTerm(
        term="атмосфера",
        target_count=3,
        background_count=1,
        log_odds=1.2,
        z_score=2.0,
    )
    assert term.language == "ru"
    assert term.to_dict()["language"] == "ru"
