"""Проверки гибридной кластеризации книг и fallback по метаданным."""

from src.nlp.cluster import ClusterBook, clean_terms, cluster_books


def _book(book_id: str, text: str, fallback: str) -> ClusterBook:
    return ClusterBook(
        book_id=book_id,
        title=book_id,
        text=text,
        fallback_key=fallback,
    )


def test_text_clusters_split_distinct_groups() -> None:
    books = [
        _book("a1", "детектив расследование улики преступление", "Россия | Детектив"),
        _book("a2", "детектив сыщик улики преступление тайна", "Россия | Детектив"),
        _book("b1", "любовь роман чувства отношения сердце", "Франция | Роман"),
        _book("b2", "любовь роман чувства свидание отношения", "Франция | Роман"),
    ]
    assignments = cluster_books(books, max_clusters=4)
    assert len(assignments) == 2
    sizes = sorted(len(item.book_ids) for item in assignments)
    assert sizes == [2, 2]
    assert {item.cluster_id for item in assignments} == {"cl:001", "cl:002"}


def test_fallback_without_text_uses_metadata_keys() -> None:
    books = [
        _book("a1", "", "Россия | Роман"),
        _book("a2", "   ", "Россия | Роман"),
        _book("b1", "", "Япония | Поэзия"),
    ]
    assignments = cluster_books(books)
    assert len(assignments) == 2
    assert assignments[0].label == "Россия | Роман"
    assert len(assignments[0].book_ids) == 2
    assert assignments[1].label == "Япония | Поэзия"


def test_empty_input_returns_no_clusters() -> None:
    assert cluster_books([]) == []


def test_clean_terms_drops_service_words_and_noise() -> None:
    terms = ("Отзывы", "в целом", "положительным", "роман", "роман", "2020s", "к", "12")
    cleaned = clean_terms(terms)
    assert "роман" in cleaned
    assert cleaned.count("роман") == 1
    for word in ("отзывы", "в целом", "положительным"):
        assert word not in cleaned
    assert "к" not in cleaned
    assert "12" not in cleaned


def test_single_book_produces_one_cluster() -> None:
    assignments = cluster_books([_book("a1", "роман любовь", "Россия | Роман")])
    assert len(assignments) == 1
    assert assignments[0].book_ids == ("a1",)
    assert assignments[0].label
