import pytest

from src.nlp.aspect import summarize_aspects


def test_aspect_rating_uses_one_to_five_scale() -> None:
    result = summarize_aspects(["The plot was great"], [4])
    assert result["Plot"].average_rating == 5.0
    assert result["Plot"].reviews == 1


def test_aspect_low_rating_is_one() -> None:
    result = summarize_aspects(["The characters were flat"], [0])
    assert result["Characters"].average_rating == 1.0


def test_unmatched_aspect_is_empty() -> None:
    result = summarize_aspects(["Nothing relevant here"], [2])
    assert result["Plot"].average_rating is None
    assert result["Plot"].reviews == 0


def test_aspect_average_stays_within_scale() -> None:
    result = summarize_aspects(["plot", "plot", "plot"], [0, 2, 4])
    assert result["Plot"].average_rating == 3.0
    assert 1 <= result["Plot"].average_rating <= 5


def test_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        summarize_aspects(["one", "two"], [1])
