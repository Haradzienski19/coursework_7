from src.nlp.sentiment import (
    SentimentClassifier,
    lexicon_score,
    polarity_counts,
    polarity_shares,
)


def test_lexicon_fallback_without_transformer() -> None:
    classifier = SentimentClassifier(use_transformer=False)
    result = classifier.classify(
        [
            "This is a great and wonderful book",
            "This is a boring and terrible book",
            "It is a book",
        ]
    )
    assert result == ["positive", "negative", "neutral"]


def test_empty_batch() -> None:
    classifier = SentimentClassifier(use_transformer=False)
    assert classifier.classify([]) == []


def test_polarity_counts_and_shares() -> None:
    counts = polarity_counts(["positive", "positive", "neutral", "negative"])
    assert counts == {"positive": 2, "neutral": 1, "negative": 1}

    shares = polarity_shares(counts)
    assert shares == {"positive": 50, "neutral": 25, "negative": 25}
    assert sum(shares.values()) == 100


def test_empty_counts() -> None:
    assert polarity_shares({}) == {"positive": 0, "neutral": 0, "negative": 0}


def test_lexicon_handles_russian_word_forms() -> None:
    classifier = SentimentClassifier(use_transformer=False)
    assert classifier.classify_with_lexicon("Книга интересная, понравилась") == "positive"
    assert classifier.classify_with_lexicon("Скучная и затянутая история") == "negative"


def test_lexicon_handles_negation() -> None:
    classifier = SentimentClassifier(use_transformer=False)
    assert classifier.classify_with_lexicon("Совсем не понравилось") == "negative"
    assert classifier.classify_with_lexicon("Не плохо, даже интересно") == "positive"
    assert classifier.classify_with_lexicon("not good at all") == "negative"


def test_lexicon_score_is_symmetric() -> None:
    assert lexicon_score("прекрасная книга") == (1, 0)
    assert lexicon_score("ужасная книга") == (0, 1)
    assert lexicon_score("обычная книга") == (0, 0)
