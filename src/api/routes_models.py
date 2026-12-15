"""Эндпоинт вкладки «Сравнение ML-моделей»."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter

from src.api.schemas import ModelsComparisonResponse
from src.config import DATA_DIR
from src.nlp.report import build_comparison
from src.utils.paths import display_path

router = APIRouter(tags=["models"])

REPORT_PATH = DATA_DIR / "results" / "evaluation_report.json"
UNAVAILABLE_NOTE = (
    "Отчёт сравнения моделей не найден. Сначала выполните "
    "`python -m src.nlp.evaluate --models logreg,nb,svm --language en --output data/results`. "
    "Нейросетевые модели (LSTM/BERT) требуют requirements-ml.txt и в базовом окружении "
    "фиксируются как ограничение."
)


@router.get("/api/models/comparison", response_model=ModelsComparisonResponse)
def read_models() -> ModelsComparisonResponse:
    if not REPORT_PATH.exists():
        return ModelsComparisonResponse(available=False, models={}, note=UNAVAILABLE_NOTE)

    try:
        report = json.loads(Path(REPORT_PATH).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return ModelsComparisonResponse(available=False, models={}, note=UNAVAILABLE_NOTE)

    comparison = build_comparison(report)
    models = report.get("models", {})
    unavailable = comparison["unavailable"]
    note = None
    if not comparison["available"]:
        note = (
            "В отчёте нет доступных моделей. Проверьте окружение: базовые модели "
            "требуют scikit-learn, нейросетевые — requirements-ml.txt."
        )
    elif unavailable:
        note = (
            "Часть моделей пропущена: причины указаны в таблице. "
            "Это ограничение окружения, а не отсутствие эксперимента."
        )
    dataset = report.get("dataset")
    if isinstance(dataset, str) and dataset:
        dataset = display_path(dataset)
    return ModelsComparisonResponse(
        available=bool(comparison["available"]),
        dataset=dataset,
        dataset_sha256=report.get("dataset_sha256"),
        created_at=report.get("created_at"),
        splits=report.get("splits"),
        models=models if isinstance(models, dict) else {},
        rows=comparison["rows"],
        unavailable=unavailable,
        environment=report.get("environment"),
        note=note,
    )
