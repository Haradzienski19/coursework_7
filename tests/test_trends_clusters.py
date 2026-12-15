"""Проверки очистки заголовков кластеров от служебных слов."""

from src.trends.clusters import _clean_label


def test_clean_label_drops_service_words() -> None:
    assert _clean_label("положительным · склоняются · отзывы", []) == ""


def test_clean_label_keeps_meaningful_parts() -> None:
    label = _clean_label("Россия | Детектив", [])
    assert label == "Россия · Детектив"


def test_clean_label_falls_back_to_terms() -> None:
    assert _clean_label("не · определено", ["роман", "проза"]) == "роман · проза"


def test_clean_label_dedupes_parts() -> None:
    assert _clean_label("роман · роман · проза", []) == "роман · проза"
