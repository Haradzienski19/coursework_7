import gzip
import json
from pathlib import Path

from src.nlp.evaluate import run

TEXTS = {
    1: "terrible boring awful flat characters, hated every page of it",
    2: "weak disappointing slow story, rather dull and predictable",
    3: "ordinary average book, nothing special about the plot",
    4: "good engaging story with interesting vivid characters",
    5: "wonderful brilliant masterpiece, loved every single page",
}


def _write_dataset(path: Path) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for rating, text in TEXTS.items():
            for index in range(8):
                record = {
                    "review_id": f"r{rating}_{index}",
                    "book_id": f"b{rating}",
                    "user_id": f"u{rating}_{index}",
                    "rating": rating,
                    "review_text": f"{text} sample {index}",
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _run_once(dataset: Path, output: Path) -> dict:
    return run(
        dataset=dataset,
        models=["logreg"],
        limit=0,
        language="en",
        test_size=0.2,
        output=output,
        bert_model_id="distilbert-base-uncased",
    )


def test_evaluation_is_reproducible(tmp_path: Path) -> None:
    dataset = tmp_path / "reviews.jsonl.gz"
    _write_dataset(dataset)

    first = _run_once(dataset, tmp_path / "first")
    second = _run_once(dataset, tmp_path / "second")

    first_metrics = first["models"]["logreg"]["grouped_book"]
    second_metrics = second["models"]["logreg"]["grouped_book"]
    assert first_metrics["f1_macro"] == second_metrics["f1_macro"]
    assert first_metrics["accuracy"] == second_metrics["accuracy"]

    report_path = tmp_path / "first" / "evaluation_report.json"
    assert report_path.exists()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["splits"]["grouped_book"]["is_clean"] is True
    assert payload["splits"]["leaked"]["is_clean"] is False
