from src.expert.cards import build_card
from src.expert.evidence import CardSection, Claim, WhyCard
from src.expert.llm import _parse_card, generate_card_with_fallback
from src.expert.models import BookContext, BookProfile
from src.expert.triggers import build_all_facts

AS_OF = 20261208


def _context() -> BookContext:
    profile = BookProfile(
        book_id="wd:Q1",
        title="Тестовая книга",
        author_id="wd:A1",
        author_name="Автор Тестов",
        first_published_year=1976,
        inception_year=None,
        year_basis="publication",
        age_category="classic",
        original_language="ru",
        has_ru_translation=True,
        discovery_source="wikidata_literary_ru",
        wikidata_id="Q1",
        wikipedia_url_ru="https://ru.wikipedia.org/wiki/Q1",
        wikipedia_url_en=None,
        awards=(),
    )
    return BookContext(
        profile=profile,
        features=None,
        trend=None,
        opinion=None,
        directions=(),
        reviews=(),
        polarities=(),
    )


def _setup():
    context = _context()
    facts = build_all_facts(context, AS_OF)
    evidence = {fact.fact_id: fact for fact in facts}
    card = build_card(context, facts, contrast=None, as_of=AS_OF)
    return context, card, evidence


class _FakeGenerator:
    def __init__(self, result):
        self.result = result
        self.calls = 0

    def generate(self, context, deterministic, evidence_by_id):
        self.calls += 1
        return self.result


def test_fallback_without_generator_uses_deterministic_card() -> None:
    _context_, card, evidence = _setup()
    result, llm_used = generate_card_with_fallback(None, _context_, card, evidence)
    assert result is card
    assert llm_used is False


def test_fallback_when_generator_returns_none() -> None:
    context, card, evidence = _setup()
    generator = _FakeGenerator(None)
    result, llm_used = generate_card_with_fallback(generator, context, card, evidence)
    assert result is card
    assert llm_used is False
    assert generator.calls == 1


def test_generator_card_is_used_when_valid() -> None:
    context, card, evidence = _setup()
    external = next(item for item in evidence.values() if item.is_external)

    llm_card = WhyCard(
        book_id=context.profile.book_id,
        title=context.profile.title,
        as_of=card.as_of,
        stream=card.stream,
        sections=(
            CardSection(
                code="why",
                title="Почему",
                claims=(Claim(text="Основано на фактах", evidence_ids=(external.fact_id,)),),
            ),
        ),
        coverage=card.coverage,
    )
    generator = _FakeGenerator(llm_card)
    result, llm_used = generate_card_with_fallback(generator, context, card, evidence)
    assert result is llm_card
    assert llm_used is True


def test_parse_card_rejects_invalid_json() -> None:
    context, card, evidence = _setup()
    assert _parse_card("not json", context, card, evidence) is None


def test_parse_card_rejects_unknown_evidence() -> None:
    context, card, evidence = _setup()
    raw = (
        '{"sections": [{"code": "why", "title": "Почему", '
        '"claims": [{"text": "Выдумка", "evidence_ids": ["ghost:1"], "confidence": "high"}]}]}'
    )
    assert _parse_card(raw, context, card, evidence) is None


def test_parse_card_accepts_valid_payload() -> None:
    context, card, evidence = _setup()
    external = next(item for item in evidence.values() if item.is_external)
    raw = (
        '{"sections": [{"code": "why", "title": "Почему", "claims": '
        f'[{{"text": "Утверждение", "evidence_ids": ["{external.fact_id}"], '
        '"confidence": "high"}]}]}'
    )
    parsed = _parse_card(raw, context, card, evidence)
    assert parsed is not None
    assert parsed.claims_total() == 1
