"""Сравнение уязвимого и группового протоколов обучения моделей."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import DATA_DIR, GROUP_COLUMN, RANDOM_STATE, TEST_SIZE
from src.nlp.dataset import load_goodreads_dataset
from src.nlp.model_registry import describe_environment, resolve_model
from src.nlp.models import (
    EvaluationResult,
    evaluate_predictions,
)
from src.nlp.split import (
    DatasetSplit,
    graph_component_stats,
    grouped_train_test_split,
    leaked_train_test_split,
)
from src.utils.paths import display_path

BASELINE_SKIPS: dict[str, str] = {
    "lstm": (
        "не входит в базовый прогон: нейросеть требует requirements-ml.txt "
        "и запускается отдельно через --models lstm"
    ),
    "bert": (
        "не входит в базовый прогон: файнтюн требует requirements-ml.txt "
        "и запускается отдельно через --models bert"
    ),
}

LOGGER = logging.getLogger("src.nlp.evaluate")

DEFAULT_DATASET = DATA_DIR / "goodreads_balanced.jsonl.gz"


def _train_and_evaluate(
    split: DatasetSplit,
    model_name: str,
    bert_model_id: str,
) -> EvaluationResult:
    if model_name == "logreg":
        from src.nlp.models import TfidfLogRegModel

        model = TfidfLogRegModel(random_state=RANDOM_STATE).fit(split.train)
    elif model_name == "nb":
        from src.nlp.models import TfidfNaiveBayesModel

        model = TfidfNaiveBayesModel().fit(split.train)
    elif model_name == "svm":
        from src.nlp.models import TfidfLinearSvmModel

        model = TfidfLinearSvmModel(random_state=RANDOM_STATE).fit(split.train)
    elif model_name == "lstm":
        from src.nlp.models import LstmClassifier

        model = LstmClassifier(random_state=RANDOM_STATE).fit(split.train)
    elif model_name == "bert":
        from src.nlp.models import finetune_bert

        model = finetune_bert(split.train, model_id=bert_model_id, random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    predictions = model.predict(split.test)
    truth = [record.rating - 1 for record in split.test]
    return evaluate_predictions(truth, predictions)


def _file_digest(path: Path) -> tuple[str | None, int | None]:
    if not path.exists():
        return None, None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest(), path.stat().st_size


def _save_confusion(result: EvaluationResult, path: Path, title: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        LOGGER.info("matplotlib не установлен, график %s пропущен", path.name)
        return

    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(result.confusion, cmap="Blues")
    axis.set_title(title)
    axis.set_xlabel("Предсказанный рейтинг")
    axis.set_ylabel("Истинный рейтинг")
    axis.set_xticks(range(5), labels=[str(value) for value in range(1, 6)])
    axis.set_yticks(range(5), labels=[str(value) for value in range(1, 6)])
    for row in range(5):
        for column in range(5):
            axis.text(
                column,
                row,
                str(result.confusion[row][column]),
                ha="center",
                va="center",
                color="black",
            )
    figure.colorbar(image, ax=axis)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _format_row(name: str, protocol: str, result: EvaluationResult) -> str:
    return (
        f"{name:<8} {protocol:<26} "
        f"acc={result.accuracy:.4f} "
        f"f1_macro={result.f1_macro:.4f} "
        f"f1_weighted={result.f1_weighted:.4f}"
    )


def run(
    dataset: Path,
    models: list[str],
    limit: int,
    language: str,
    test_size: float,
    output: Path,
    bert_model_id: str,
) -> dict[str, Any]:
    records, stats = load_goodreads_dataset(
        dataset,
        limit=limit,
        language=language,
        seed=RANDOM_STATE,
    )
    if not records:
        raise SystemExit("После фильтрации не осталось ни одного отзыва")

    leaked = leaked_train_test_split(records, test_size=test_size)
    grouped = grouped_train_test_split(records, group_key=GROUP_COLUMN, test_size=test_size)
    user_holdout = grouped_train_test_split(records, group_key="user_id", test_size=test_size)

    dataset_sha256, dataset_size = _file_digest(dataset)
    report: dict[str, Any] = {
        "schema_version": 2,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": display_path(dataset),
        "dataset_sha256": dataset_sha256,
        "dataset_size_bytes": dataset_size,
        "environment": describe_environment(),
        "load_stats": stats.as_dict(),
        "graph_components": graph_component_stats(records),
        "splits": {
            "leaked": leaked.report.as_dict(),
            "grouped_book": grouped.report.as_dict(),
            "grouped_user": user_holdout.report.as_dict(),
        },
        "models": {},
        "models_unavailable": {},
    }

    for model_name in models:
        spec = resolve_model(model_name)
        if spec is None:
            report["models_unavailable"][model_name] = f"неизвестная модель: {model_name}"
            LOGGER.warning("Модель %s пропущена: неизвестное имя", model_name)
            continue
        if not spec.available:
            reason = spec.unavailable_reason() or "недоступна в текущем окружении"
            report["models_unavailable"][spec.name] = reason
            report["models"][spec.name] = {
                "status": "skipped",
                "label": spec.label,
                "family": spec.family,
                "requires": list(spec.requires),
                "reason": reason,
            }
            LOGGER.info("Модель %s пропущена: %s", spec.name, reason)
            continue

        LOGGER.info("Обучение модели %s", spec.name)
        leaked_result = _train_and_evaluate(leaked, spec.name, bert_model_id)
        grouped_result = _train_and_evaluate(grouped, spec.name, bert_model_id)
        user_result = _train_and_evaluate(user_holdout, spec.name, bert_model_id)

        print(_format_row(spec.name, "leaked (старый протокол)", leaked_result))
        print(_format_row(spec.name, "grouped by book_id", grouped_result))
        print(_format_row(spec.name, "grouped by user_id", user_result))

        _save_confusion(
            grouped_result, output / f"confusion_{spec.name}_grouped.png", f"{spec.name}: book_id"
        )
        _save_confusion(
            leaked_result, output / f"confusion_{spec.name}_leaked.png", f"{spec.name}: leaked"
        )

        report["models"][spec.name] = {
            "status": "ok",
            "label": spec.label,
            "family": spec.family,
            "leaked": leaked_result.as_dict(),
            "grouped_book": grouped_result.as_dict(),
            "grouped_user": user_result.as_dict(),
            "f1_macro_gap": round(leaked_result.f1_macro - grouped_result.f1_macro, 4),
        }

    for name, reason in BASELINE_SKIPS.items():
        if name in report["models"] or name in report["models_unavailable"]:
            continue
        spec = resolve_model(name)
        report["models"][name] = {
            "status": "skipped",
            "label": spec.label if spec else name,
            "family": spec.family if spec else None,
            "requires": list(spec.requires) if spec else [],
            "reason": reason,
        }

    output.mkdir(parents=True, exist_ok=True)
    report_path = output / "evaluation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Отчёт сохранён: %s", report_path)
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Оценка моделей рейтинга с групповым разбиением")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=0, help="0 — использовать все отзывы")
    parser.add_argument("--language", default="en", choices=["en", "ru", "any"])
    parser.add_argument("--test-size", type=float, default=TEST_SIZE)
    parser.add_argument(
        "--models",
        default="logreg,nb,svm",
        help="Список через запятую: logreg,nb,svm,lstm,bert",
    )
    parser.add_argument("--bert-model-id", default="distilbert-base-uncased")
    parser.add_argument("--output", type=Path, default=DATA_DIR / "results")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    models = [name.strip() for name in args.models.split(",") if name.strip()]
    run(
        dataset=args.dataset,
        models=models,
        limit=args.limit,
        language=args.language,
        test_size=args.test_size,
        output=args.output,
        bert_model_id=args.bert_model_id,
    )


if __name__ == "__main__":
    main()
