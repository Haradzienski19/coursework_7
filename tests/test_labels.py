import pytest

from src.nlp.labels import (
    class_labels,
    decode_indices,
    encode_ratings,
    index_to_polarity,
    normalize_sentiment_label,
    rating_to_polarity,
)


def test_encode_decode_roundtrip() -> None:
    ratings = [1, 2, 3, 4, 5]
    assert encode_ratings(ratings) == [0, 1, 2, 3, 4]
    assert decode_indices(encode_ratings(ratings)) == ratings


def test_decoded_values_start_at_one() -> None:
    decoded = decode_indices(range(5))
    assert decoded == [1, 2, 3, 4, 5]
    assert min(decoded) == 1
    assert 0 not in decoded


def test_invalid_values_rejected() -> None:
    with pytest.raises(ValueError):
        encode_ratings([0])
    with pytest.raises(ValueError):
        encode_ratings([6])
    with pytest.raises(ValueError):
        decode_indices([5])


def test_polarity_mapping() -> None:
    assert rating_to_polarity(1) == "negative"
    assert rating_to_polarity(3) == "neutral"
    assert rating_to_polarity(5) == "positive"
    assert index_to_polarity(0) == "negative"
    assert index_to_polarity(2) == "neutral"
    assert index_to_polarity(4) == "positive"


def test_class_labels_are_ratings() -> None:
    assert class_labels() == ["1", "2", "3", "4", "5"]


@pytest.mark.parametrize(
    ("label", "score", "expected"),
    [
        ("Very Positive", None, "positive"),
        ("VERY NEGATIVE", None, "negative"),
        ("Neutral", None, "neutral"),
        ("1 star", None, "negative"),
        ("3 stars", None, "neutral"),
        ("5 stars", None, "positive"),
        ("LABEL_0", None, "negative"),
        ("LABEL_2", None, "neutral"),
        ("LABEL_4", None, "positive"),
        ("", 0.9, "positive"),
        ("", 0.1, "negative"),
        ("unknown", 0.5, "neutral"),
        ("LABEL_9", None, "neutral"),
    ],
)
def test_normalize_sentiment_label(label: str, score: float | None, expected: str) -> None:
    assert normalize_sentiment_label(label, score) == expected
