from src.nlp.opinions import ReviewItem, analyze_reviews, review_text_hash
from src.nlp.sentiment import SentimentClassifier

LONG_POSITIVE_RU = (
    "Читать было прекрасно и отлично, сюжет захватывающе увлекает, персонажи яркие, "
    "очень понравилось, книга произвела сильное впечатление на читателя."
)
LONG_NEGATIVE_RU = (
    "Отзыв разочарованного читателя: сюжет скучный, герои плоские, "
    "стиль слабый, а концовка слита и оставила неприятное впечатление."
)


def _reviews(texts: list[str]) -> list[ReviewItem]:
    return [
        ReviewItem(source_id="Fantlab", source_url="https://fantlab.ru/work1", text=text)
        for text in texts
    ]


def test_review_hash_normalizes_whitespace() -> None:
    assert review_text_hash("текст   отзыва") == review_text_hash("текст отзыва")


def test_review_language_detection() -> None:
    ru = ReviewItem("Fantlab", "u", "Это русский текст отзыва о книге")
    en = ReviewItem("Goodreads", "u", "This is an english review about the book")
    assert ru.language == "ru"
    assert en.language == "en"


def test_empty_reviews_produce_coverage_note() -> None:
    classifier = SentimentClassifier(use_transformer=False)
    opinion = analyze_reviews("b1", "second_wave", [], classifier)

    assert opinion.reviews_total == 0
    assert opinion.coverage_note is not None
    assert opinion.sources == ()
    assert opinion.sentiment_source == "lexicon"


def test_analyze_reviews_counts_shares_and_themes() -> None:
    classifier = SentimentClassifier(use_transformer=False)
    texts = (
        [LONG_POSITIVE_RU] * 4 + [LONG_NEGATIVE_RU] * 2 + ["Обычный отзыв о книге без эмоций"] * 2
    )
    opinion = analyze_reviews("b1", "new_wave", _reviews(texts), classifier, min_reviews=1)

    assert opinion.reviews_total == len(texts)
    assert sum(opinion.counts.values()) == len(texts)
    assert sum(opinion.shares.values()) == 100
    assert opinion.counts["positive"] >= 1
    assert opinion.counts["negative"] >= 1
    assert opinion.themes_positive
    assert opinion.topics
    assert opinion.coverage_note is None
    assert opinion.sources == ("Fantlab",)


def test_small_sample_yields_coverage_note() -> None:
    classifier = SentimentClassifier(use_transformer=False)
    opinion = analyze_reviews("b1", None, _reviews([LONG_POSITIVE_RU]), classifier, min_reviews=5)
    assert opinion.coverage_note is not None
    assert "мало отзывов" in opinion.coverage_note


def test_opinion_serializes() -> None:
    classifier = SentimentClassifier(use_transformer=False)
    opinion = analyze_reviews(
        "b1", "new_wave", _reviews([LONG_POSITIVE_RU, LONG_NEGATIVE_RU]), classifier, min_reviews=1
    )
    payload = opinion.as_dict()
    assert payload["book_id"] == "b1"
    assert set(payload["counts"]) == {"positive", "neutral", "negative"}
    assert isinstance(payload["topics"], list)
