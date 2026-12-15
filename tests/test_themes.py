from collections import Counter

from src.nlp.themes import build_theme_list, count_themes, ru_theme, summary_from_themes


def test_count_themes_uses_given_polarities() -> None:
    texts = ["Great plot and characters", "Boring plot"]
    polarities = ["positive", "negative"]
    grouped = count_themes(texts, polarities)

    assert grouped["positive"]["Plot / Story"] >= 1
    assert grouped["negative"]["Plot / Story"] >= 1
    assert grouped["positive"]["Characters"] >= 1


def test_theme_labels_are_russian() -> None:
    assert ru_theme("Plot / Story") == "Сюжет"
    themes = build_theme_list(Counter({"Plot / Story": 3, "Humor": 1}))
    assert themes[0] == {"theme": "Сюжет", "score": 75}


def test_summary_contains_direction() -> None:
    summary = summary_from_themes(
        [{"theme": "Сюжет", "score": 80}],
        [{"theme": "Темп", "score": 40}],
        {"positive": 60, "neutral": 20, "negative": 20},
    )
    assert "положительн" in summary
    assert "Сюжет" in summary
    assert "Темп" in summary


def test_summary_has_no_service_words() -> None:
    summary = summary_from_themes(
        [{"theme": "Сюжет", "score": 80}],
        [{"theme": "Темп", "score": 40}],
        {"positive": 10, "neutral": 5, "negative": 20},
    )
    lowered = summary.lower()
    for word in ("отзыв", "в целом", "склоняются", "положительным"):
        assert word not in lowered
