from src.expert.evidence import (
    CardSection,
    Claim,
    Evidence,
    WhyCard,
    stable_fact_id,
    validate_card,
)

BOOK_ID = "wd:Q1"


def _external(fact_id: str = "metadata:1") -> Evidence:
    return Evidence(
        fact_id=fact_id,
        book_id=BOOK_ID,
        fact_type="metadata",
        statement="Книга опубликована",
        source_kind="external",
        source_name="Wikidata",
        source_url="https://www.wikidata.org/wiki/Q1",
    )


def _internal(fact_id: str = "metric:1") -> Evidence:
    return Evidence(
        fact_id=fact_id,
        book_id=BOOK_ID,
        fact_type="metric",
        statement="Z_30=2.0",
        source_kind="internal",
        source_name="mart_book_trend",
    )


def test_stable_fact_id_is_deterministic() -> None:
    assert stable_fact_id("wd:Q1", "award", "0") == stable_fact_id("wd:Q1", "award", "0")
    assert stable_fact_id("wd:Q1", "award", "0") != stable_fact_id("wd:Q1", "award", "1")


def _card(claims: list[Claim]) -> WhyCard:
    return WhyCard(
        book_id=BOOK_ID,
        title="Книга",
        as_of=20261208,
        stream="second_wave",
        sections=(CardSection(code="why", title="Почему", claims=tuple(claims)),),
    )


def test_card_with_valid_external_evidence_passes() -> None:
    external = _external()
    card = _card([Claim(text="Текст", evidence_ids=(external.fact_id,))])
    valid, errors = validate_card(card, {external.fact_id: external})
    assert valid, errors


def test_claim_without_evidence_is_rejected() -> None:
    card = _card([Claim(text="Текст", evidence_ids=())])
    valid, errors = validate_card(card, {})
    assert not valid
    assert any("без доказательств" in error for error in errors)


def test_unknown_evidence_id_is_rejected() -> None:
    card = _card([Claim(text="Текст", evidence_ids=("missing:1",))])
    valid, errors = validate_card(card, {})
    assert not valid
    assert any("неизвестный факт" in error for error in errors)


def test_external_evidence_without_url_is_rejected() -> None:
    external = Evidence(
        fact_id="metadata:bad",
        book_id=BOOK_ID,
        fact_type="metadata",
        statement="Книга",
        source_kind="external",
        source_url="not-a-url",
    )
    card = _card([Claim(text="Текст", evidence_ids=(external.fact_id,))])
    valid, errors = validate_card(card, {external.fact_id: external})
    assert not valid
    assert any("без корректной ссылки" in error for error in errors)


def test_card_without_external_link_is_rejected() -> None:
    internal = _internal()
    card = _card([Claim(text="Текст", evidence_ids=(internal.fact_id,))])
    valid, errors = validate_card(card, {internal.fact_id: internal})
    assert not valid
    assert any("внешней ссылки" in error for error in errors)


def test_evidence_from_another_book_is_rejected() -> None:
    external = _external()
    other = Evidence(
        fact_id="metadata:other",
        book_id="wd:Q2",
        fact_type="metadata",
        statement="Другая книга",
        source_kind="external",
        source_url="https://www.wikidata.org/wiki/Q2",
    )
    card = _card([Claim(text="Текст", evidence_ids=(other.fact_id,))])
    valid, errors = validate_card(card, {other.fact_id: other})
    assert not valid
    assert any("другой книге" in error for error in errors)
    assert external.book_id == BOOK_ID
