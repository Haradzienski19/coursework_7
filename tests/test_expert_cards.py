from src.expert.cards import build_card
from src.expert.evidence import validate_card
from src.expert.models import (
    BookContext,
    BookProfile,
    DirectionInfo,
    OpinionInfo,
    TrendInfo,
)
from src.expert.triggers import build_all_facts

AS_OF = 20261208


def _profile(**overrides: object) -> BookProfile:
    data: dict[str, object] = {
        "book_id": "wd:Q1",
        "title": "Тестовая книга",
        "author_id": "wd:A1",
        "author_name": "Автор Тестов",
        "first_published_year": 1976,
        "inception_year": None,
        "year_basis": "publication",
        "age_category": "classic",
        "original_language": "ru",
        "has_ru_translation": True,
        "discovery_source": "wikidata_literary_ru",
        "wikidata_id": "Q1",
        "wikipedia_url_ru": "https://ru.wikipedia.org/wiki/Q1",
        "wikipedia_url_en": None,
        "awards": ("Премия",),
    }
    data.update(overrides)
    return BookProfile(**data)  # type: ignore[arg-type]


def _context(**overrides: object) -> BookContext:
    trend = TrendInfo(
        run_id="trend:1",
        as_of=AS_OF,
        stream="second_wave",
        score=3.5,
        rank=2,
        z_score_30=2.4,
        accel_7_30=0.9,
        views_30=120,
        views_365=800,
        ru_share_30=0.6,
        world_share_30=0.4,
    )
    opinion = OpinionInfo(
        run_id="op-1",
        as_of=AS_OF,
        reviews_total=10,
        positive=6,
        neutral=3,
        negative=1,
        positive_share=60.0,
        neutral_share=30.0,
        negative_share=10.0,
        sentiment_source="lexicon",
        themes_positive=({"theme": "Сюжет", "score": 70},),
        themes_negative=({"theme": "Темп", "score": 40},),
        topics=(),
        theme_summary="Преобладают положительные отзывы",
        sources=("Fantlab",),
        coverage_note=None,
    )
    direction = DirectionInfo(
        direction_id="dir:1",
        macro_region="Россия",
        genre="роман",
        form="проза",
        rank=1,
        score=5.0,
        trend_books=3,
    )
    data: dict[str, object] = {
        "profile": _profile(),
        "features": None,
        "trend": trend,
        "opinion": opinion,
        "directions": (direction,),
        "reviews": (),
        "polarities": (),
    }
    data.update(overrides)
    return BookContext(**data)  # type: ignore[arg-type]


def _card(context: BookContext):
    facts = build_all_facts(context, AS_OF)
    card = build_card(context, facts, contrast=None, as_of=AS_OF)
    return card, facts, {fact.fact_id: fact for fact in facts}


def test_card_contains_expected_sections() -> None:
    card, _facts, evidence = _card(_context())
    codes = [section.code for section in card.sections]
    assert codes[0] == "what"
    assert "why" in codes
    assert "opinions" in codes
    assert "audience" in codes
    valid, errors = validate_card(card, evidence)
    assert valid, errors


def test_audience_claim_is_low_confidence_hypothesis() -> None:
    card, _facts, _evidence = _card(_context())
    audience = next(section for section in card.sections if section.code == "audience")
    claim = audience.claims[0]
    assert claim.confidence == "low"
    assert "гипотеза" in claim.text


def test_card_without_facts_fails_validation() -> None:
    card = build_card(_context(), [], contrast=None, as_of=AS_OF)
    valid, errors = validate_card(card, {})
    assert not valid
    assert errors


def test_card_coverage_reports_reviews_and_triggers() -> None:
    card, _facts, _evidence = _card(_context())
    assert card.coverage["reviews"] == 10
    assert card.coverage["opinions"] is True
    assert card.coverage["external_triggers"] >= 1


def test_card_summary_is_concise_digest() -> None:
    card, _facts, _evidence = _card(_context())
    assert card.summary.startswith("«Тестовая книга» — Автор Тестов, 1976")
    assert card.summary.endswith(".")
    opinions = next(section for section in card.sections if section.code == "opinions")
    opinion_texts = {claim.text.strip() for claim in opinions.claims}
    assert card.summary.strip() not in opinion_texts
