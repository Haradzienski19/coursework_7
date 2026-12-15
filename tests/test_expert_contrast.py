from collections import Counter

from src.expert.contrast import (
    compare_reviews,
    is_noise_term,
    log_odds_terms,
    proper_name_tokens,
    term_counts,
    tokenize,
)
from src.nlp.wordclouds import STOP_WORDS


def test_tokenize_keeps_only_letter_tokens() -> None:
    assert tokenize("Привет, мир! 42 book") == ["привет", "мир", "book"]


def test_is_noise_term_filters_markup_and_mixed_scripts() -> None:
    assert is_noise_term("quot")
    assert is_noise_term("http")
    assert is_noise_term("словоword")
    assert is_noise_term("aaaa")
    assert not is_noise_term("атмосфера")
    assert not is_noise_term("дракон летит")


def test_proper_name_tokens_detects_capitalized_names() -> None:
    texts = ["Генрик Сенкевич писал", "Генрик Сенкевич создал героя", "роман о Сенкевиче"]
    names = proper_name_tokens(texts)
    assert "генрик" in names
    assert "сенкевич" in names


def test_compare_reviews_drops_proper_names_and_entities() -> None:
    book = ["Генрик Сенкевич quot атмосфера прекрасна"] * 3
    background = ["обычный фон без имён"] * 3
    result = compare_reviews(book, background, book[:2], book[2:], min_count=1)
    terms = {term.term for term in result.book_vs_background}
    assert "генрик" not in terms
    assert "сенкевич" not in terms
    assert "quot" not in terms
    assert "атмосфера" in terms


def test_term_counts_adds_bigrams_and_drops_stopwords() -> None:
    counts = term_counts(["Новый мир и книга"], stopwords=STOP_WORDS)
    assert "новый мир" in counts
    assert "книга" not in counts
    assert "мир" in counts


def test_log_odds_favours_terms_overrepresented_in_target() -> None:
    target = Counter({"дракон": 6, "магия": 4, "нейтрально": 1})
    background = Counter({"нейтрально": 6, "дракон": 1})
    terms = log_odds_terms(target, background, min_count=1, top_n=5)
    by_term = {term.term: term for term in terms}
    assert by_term["дракон"].log_odds > 0
    assert by_term["дракон"].z_score > 0
    assert by_term["магия"].log_odds > 0


def test_log_odds_returns_empty_for_empty_corpus() -> None:
    assert log_odds_terms(Counter(), Counter({"a": 1})) == ()
    assert log_odds_terms(Counter({"a": 1}), Counter()) == ()


def test_compare_reviews_marks_praise_and_criticism() -> None:
    book = [
        "Прекрасный сюжет и яркие герои, читается на одном дыхании",
        "Отличный язык, глубокие персонажи, рекомендую всем",
        "Замечательная атмосфера и сильная драматургия",
    ]
    positive = book[:2]
    negative = ["Скучный сюжет, плоские герои и слабый финал"]
    background = ["Обычный текст без ярких деталей"] * 3

    result = compare_reviews(book, background, positive, negative, top_n=5, min_count=1)

    assert result.book_vs_background
    assert result.praise_terms
    assert result.criticism_terms
    assert result.background_reviews == 3
    assert not result.is_empty


def test_compare_reviews_without_reviews_is_empty_with_note() -> None:
    result = compare_reviews([], ["фон один", "фон два"], [], [])
    assert result.is_empty
    assert result.coverage_note is not None


def test_compare_reviews_filters_platform_boilerplate() -> None:
    book = ["Товар куплен рецензий рейтинг дракон летит"] * 3
    background = ["обычный фон без меток"] * 3
    result = compare_reviews(book, background, book[:2], book[2:], min_count=1)
    terms = {term.term for term in result.book_vs_background}
    assert "товар" not in terms
    assert "рецензий" not in terms
    assert "рейтинг" not in terms


def test_compare_reviews_is_deterministic() -> None:
    book = ["дракон и магия", "дракон снова", "магия дракона"]
    background = ["обычный фон", "другой фон"]
    first = compare_reviews(book, background, book[:2], book[2:], min_count=1).to_dict()
    second = compare_reviews(book, background, book[:2], book[2:], min_count=1).to_dict()
    assert first == second
