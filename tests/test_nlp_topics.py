"""Тематическое моделирование NMF: чистка служебных токенов и чисел."""

from __future__ import annotations

from src.nlp.topics import Topic, _dedupe_topics, run_topic_modeling


def test_dedupe_topics_removes_near_duplicates() -> None:
    topics = [
        Topic(topic_id=0, keywords=("дракон", "магия", "полет", "огонь", "клинок")),
        Topic(topic_id=1, keywords=("дракон", "магия", "полет", "пламя", "щит")),
        Topic(topic_id=2, keywords=("любовь", "сердце", "судьба", "встреча", "разлука")),
    ]

    kept, remap = _dedupe_topics(topics)

    assert [topic.keywords[0] for topic in kept] == ["дракон", "любовь"]
    assert remap == {0: 0, 1: 0, 2: 1}
    assert [topic.topic_id for topic in kept] == [0, 1]


def test_dedupe_topics_keeps_distinct_topics() -> None:
    topics = [
        Topic(topic_id=0, keywords=("дракон", "магия", "полет")),
        Topic(topic_id=1, keywords=("любовь", "сердце", "судьба")),
    ]

    kept, remap = _dedupe_topics(topics)

    assert len(kept) == 2
    assert remap == {0: 0, 1: 1}


def test_topics_exclude_numeric_and_service_tokens() -> None:
    texts = [
        "товар понравилась рецензия 2023 10 атмосфера книги прекрасная",
        "товар понравилась рецензия 2019 14 атмосфера книги уютная",
        "товар понравилась рецензия 2021 12 атмосфера книги светлая",
    ]
    result = run_topic_modeling(texts, n_topics=2, stop_words=("товар", "рецензия", "понравилась"))
    keywords = {word for topic in result.topics for word in topic.keywords}
    assert "2023" not in keywords
    assert "товар" not in keywords
    assert "рецензия" not in keywords
    assert keywords  # содержательные слова остаются


def test_topics_empty_corpus_returns_empty() -> None:
    result = run_topic_modeling([], n_topics=3)
    assert result.topics == []
    assert result.document_topics == []


def test_topics_all_stopwords_degrades_gracefully() -> None:
    texts = ["товар рецензия 2023 10", "товар рецензия 2019 14"]
    result = run_topic_modeling(texts, n_topics=2, stop_words=("товар", "рецензия"))
    assert result.topics == []
    assert result.document_topics == []
