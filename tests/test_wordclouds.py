from src.nlp import wordclouds


def test_tokenize_drops_stopwords_and_short_words() -> None:
    tokens = wordclouds.tokenize_for_wordcloud("The book was great and wonderful")
    assert tokens == ["great", "wonderful"]


def test_collect_by_polarity_keeps_matching_texts() -> None:
    texts = ["good one", "bad one", "neutral one"]
    polarities = ["positive", "negative", "neutral"]
    assert wordclouds.collect_texts_by_polarity(texts, polarities, "positive") == ["good one"]


def test_generate_wordclouds_uses_given_labels(monkeypatch) -> None:
    received: dict[str, str] = {}

    def fake_build(tokens_text: str) -> str:
        return tokens_text

    monkeypatch.setattr(wordclouds, "build_wordcloud", fake_build)
    result = wordclouds.generate_wordclouds(
        ["great wonderful", "terrible boring"],
        ["positive", "negative"],
    )
    received.update(result)

    assert "great" in str(received["positive"])
    assert "terrible" not in str(received["positive"])
    assert "terrible" in str(received["negative"])
    assert "great" not in str(received["negative"])


def test_generate_wordclouds_without_matching_text(monkeypatch) -> None:
    monkeypatch.setattr(wordclouds, "build_wordcloud", lambda tokens_text: None)
    result = wordclouds.generate_wordclouds(["text"], ["neutral"])
    assert result == {"positive": None, "negative": None}
