from src.expert.contrast import ContrastResult, ContrastTerm
from src.expert.evidence import Evidence
from src.expert.models import (
    AdaptationInfo,
    BookContext,
    BookProfile,
    DirectionInfo,
    OpinionInfo,
    ReviewSample,
    TrendInfo,
)
from src.expert.triggers import (
    build_all_facts,
    direction_facts,
    external_facts,
    metric_facts,
    opinion_facts,
    review_example_facts,
)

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
        "awards": (),
    }
    data.update(overrides)
    return BookProfile(**data)  # type: ignore[arg-type]


def _context(profile: BookProfile | None = None, **overrides: object) -> BookContext:
    data: dict[str, object] = {
        "profile": profile or _profile(),
        "features": None,
        "trend": None,
        "opinion": None,
        "directions": (),
        "reviews": (),
        "polarities": (),
    }
    data.update(overrides)
    return BookContext(**data)  # type: ignore[arg-type]


def _types(facts: list[Evidence]) -> dict[str, list[Evidence]]:
    grouped: dict[str, list[Evidence]] = {}
    for fact in facts:
        grouped.setdefault(fact.fact_type, []).append(fact)
    return grouped


def test_anniversary_fact_on_round_year() -> None:
    facts = external_facts(_context(), AS_OF)
    grouped = _types(facts)
    assert len(grouped["anniversary"]) == 1
    fact = grouped["anniversary"][0]
    assert fact.is_external
    assert fact.source_url == "https://www.wikidata.org/wiki/Q1"
    assert "50" in fact.statement


def test_anniversary_absent_without_year_or_on_non_round_year() -> None:
    no_year = _context(_profile(first_published_year=None, wikidata_id=None))
    assert "anniversary" not in _types(external_facts(no_year, AS_OF))

    odd_year = _context(_profile(first_published_year=1977))
    assert "anniversary" not in _types(external_facts(odd_year, AS_OF))


def test_award_fact_uses_work_wikidata_link() -> None:
    profile = _profile(awards=("Нобелевская премия по литературе", "Букер"))
    facts = external_facts(_context(profile), AS_OF)
    awards = _types(facts)["award"]
    assert len(awards) == 2
    assert all(fact.source_url == "https://www.wikidata.org/wiki/Q1" for fact in awards)
    assert all("В Wikidata" in fact.statement for fact in awards)


def test_award_fact_requires_url() -> None:
    profile = _profile(awards=("Премия",), wikidata_id=None, wikipedia_url_ru=None)
    facts = external_facts(_context(profile), AS_OF)
    assert "award" not in _types(facts)


def test_nobel_context_fact_with_provenance() -> None:
    profile = _profile(discovery_source="nobel")
    facts = external_facts(_context(profile), AS_OF)
    nobel = _types(facts)["nobel_context"]
    assert len(nobel) == 1
    assert nobel[0].source_name == "NobelPrize.org"
    assert nobel[0].source_url.startswith("https://www.nobelprize.org/")


def test_adaptation_facts_from_wikidata() -> None:
    adaptations = [
        AdaptationInfo(book_id="wd:Q1", film_qid="Q99", film_label="Экранизация", year=2005)
    ]
    facts = external_facts(_context(), AS_OF, adaptations)
    adapt = _types(facts)["adaptation"]
    assert len(adapt) == 1
    assert adapt[0].source_url == "https://www.wikidata.org/wiki/Q99"
    assert "2005" in adapt[0].statement


def test_direction_fact_is_internal_with_metrics() -> None:
    direction = DirectionInfo(
        direction_id="dir:1",
        macro_region="Россия",
        genre="роман",
        form="проза",
        rank=1,
        score=5.0,
        trend_books=3,
    )
    facts = direction_facts(_context(directions=(direction,)))
    assert len(facts) == 1
    assert facts[0].source_kind == "internal"
    assert facts[0].payload["direction_id"] == "dir:1"


def test_opinion_facts_report_coverage() -> None:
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
        topics=({"topic_id": 0, "keywords": ["дракон", "магия"]},),
        theme_summary="Преобладают положительные отзывы",
        sources=("Fantlab",),
        coverage_note=None,
    )
    facts = opinion_facts(_context(opinion=opinion))
    grouped = _types(facts)
    assert "opinion" in grouped
    assert "theme" in grouped
    assert "topic" in grouped
    assert grouped["opinion"][0].payload["reviews_total"] == 10


def test_review_example_facts_link_to_source() -> None:
    review = ReviewSample(
        source_id="Fantlab",
        source_url="https://fantlab.ru/work1",
        text="Дракон и магия увлекают читателя",
        text_hash="h1",
    )
    term = ContrastTerm(
        term="дракон", target_count=2, background_count=0, log_odds=1.0, z_score=1.0
    )
    contrast = ContrastResult(
        book_vs_background=(term,),
        praise_terms=(),
        criticism_terms=(),
        background_reviews=5,
    )
    facts = review_example_facts(_context(reviews=(review,)), contrast)
    assert len(facts) == 1
    assert facts[0].source_kind == "review"
    assert facts[0].source_url == "https://fantlab.ru/work1"


def test_build_all_facts_is_stable_and_ordered() -> None:
    first = build_all_facts(_context(), AS_OF)
    second = build_all_facts(_context(), AS_OF)
    assert [fact.fact_id for fact in first] == [fact.fact_id for fact in second]
    assert first[0].fact_type == "metadata"


def test_metric_fact_humanizes_stream_code() -> None:
    trend = TrendInfo(
        run_id="tr-1",
        as_of=AS_OF,
        stream="new_wave",
        score=3.0,
        rank=1,
        z_score_30=2.0,
        accel_7_30=1.0,
        views_30=100,
        views_365=1000,
        ru_share_30=0.5,
        world_share_30=0.5,
    )
    facts = metric_facts(_context(trend=trend))
    signal = next(fact for fact in facts if fact.fact_type == "trend_signal")
    assert "«Новая волна»" in signal.statement
    assert "new_wave" not in signal.statement


def test_opinion_facts_flag_shared_themes() -> None:
    opinion = OpinionInfo(
        run_id="op-1",
        as_of=AS_OF,
        reviews_total=12,
        positive=7,
        neutral=3,
        negative=2,
        positive_share=58.0,
        neutral_share=25.0,
        negative_share=17.0,
        sentiment_source="lexicon",
        themes_positive=({"theme": "Сюжет", "score": 70}, {"theme": "Атмосфера", "score": 60}),
        themes_negative=({"theme": "Сюжет", "score": 40}, {"theme": "Темп", "score": 35}),
        topics=(),
        theme_summary=None,
        sources=("Fantlab",),
        coverage_note=None,
    )
    facts = opinion_facts(_context(opinion=opinion))
    themes = {fact.payload["polarity"]: fact for fact in facts if fact.fact_type == "theme"}
    assert themes["positive"].payload["shared_with_negative"] == ["Сюжет"]
    assert "разным контекстом" in themes["positive"].statement
    assert "Совпадает" in themes["negative"].statement
