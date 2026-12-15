"""Проверки формирования таблицы сравнения ML-моделей."""

from src.nlp.report import build_comparison

REPORT = {
    "dataset": "data/goodreads.jsonl.gz",
    "models": {
        "logreg": {
            "status": "ok",
            "label": "TF-IDF + LogisticRegression",
            "family": "linear",
            "leaked": {"accuracy": 0.5, "f1_macro": 0.49, "f1_weighted": 0.49},
            "grouped_book": {"accuracy": 0.51, "f1_macro": 0.5, "f1_weighted": 0.5},
            "grouped_user": {"accuracy": 0.5, "f1_macro": 0.48, "f1_weighted": 0.48},
            "f1_macro_gap": 0.0,
        },
        "lstm": {
            "status": "skipped",
            "label": "BiLSTM",
            "family": "neural",
            "requires": ["torch"],
            "reason": "не входит в базовый прогон",
        },
    },
    "models_unavailable": {},
}


def test_comparison_builds_rows_for_available_models() -> None:
    comparison = build_comparison(REPORT)
    assert comparison["available"] is True
    assert len(comparison["rows"]) == 3
    protocols = {row["protocol_key"] for row in comparison["rows"]}
    assert protocols == {"leaked", "grouped_book", "grouped_user"}
    assert all(row["model"] == "logreg" for row in comparison["rows"])


def test_comparison_reports_skipped_models_with_reason() -> None:
    comparison = build_comparison(REPORT)
    assert comparison["unavailable"]
    item = comparison["unavailable"][0]
    assert item["model"] == "lstm"
    assert item["status"] == "skipped"
    assert item["reason"] == "не входит в базовый прогон"


def test_comparison_handles_malformed_report() -> None:
    comparison = build_comparison({"models": []})
    assert comparison["available"] is False
    assert comparison["rows"] == []


def test_comparison_merges_legacy_unavailable_map() -> None:
    report = {
        "models": {},
        "models_unavailable": {"bert": "нет transformers"},
    }
    comparison = build_comparison(report)
    assert comparison["available"] is False
    assert comparison["unavailable"][0]["model"] == "bert"
    assert comparison["unavailable"][0]["reason"] == "нет transformers"
