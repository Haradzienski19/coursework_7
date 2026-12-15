"""Калибровка порогов детектора на контрольном наборе кейсов (Этап 2).

Скрипт оценивает правила ``src/trends/classifier.py`` на реальном снимке:
подбирает пороги, максимизируя баланс полноты и специфичности, и сохраняет
метрики вместе с выбранными значениями. Контрольный набор используется
только для оценки: сам детектор книг не знает.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import DEMO_DB_PATH  # noqa: E402
from src.olap.db import OlapDatabase  # noqa: E402
from src.trends.classifier import STREAMS, classify, passes_noise_gate  # noqa: E402
from src.trends.config import DEFAULT_THRESHOLDS, TrendThresholds  # noqa: E402
from src.trends.features import BookFeatures, load_features, resolve_as_of  # noqa: E402
from src.trends.service import quantile  # noqa: E402

LOGGER = logging.getLogger("scripts.calibrate_trends")

DEFAULT_CASES_PATH = _PROJECT_ROOT / "tests" / "data" / "control_cases.json"
DEFAULT_OUTPUT_PATH = _PROJECT_ROOT / "data" / "trend_calibration.json"

GRID: dict[str, tuple[float, ...]] = {
    "new_z": (1.0, 1.2, 1.5, 1.8),
    "new_accel": (-1.0, -0.5, 0.0, 0.5, 1.0),
    "classic_z": (1.2, 1.5, 1.8, 2.0, 2.5),
    "persistence_min": (0.3, 0.5, 0.7),
    "early_accel": (0.6, 0.9, 1.2, 1.5),
    "early_z_min": (0.0, 0.3),
    "early_z_max": (1.5, 2.0, 2.5),
    "world_z_min": (0.5, 0.8, 1.0),
    "world_ru_gap": (0.0, 0.25, 0.5),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Калибровка порогов детектора трендов")
    parser.add_argument("--db", type=Path, default=DEMO_DB_PATH)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--log-level", default="INFO")
    return parser


def resolve_books(db: OlapDatabase, cases: list[dict[str, Any]]) -> dict[str, str | None]:
    """Сопоставляет кейс с book_id снимка: по book_id, wikidata_id или названию."""
    resolved: dict[str, str | None] = {}
    for case in cases:
        case_id = str(case["case_id"])
        book_id = case.get("book_id")
        if book_id:
            resolved[case_id] = str(book_id)
            continue
        wikidata_id = case.get("wikidata_id")
        if wikidata_id:
            value = db.scalar("SELECT book_id FROM dim_book WHERE wikidata_id = ?", [wikidata_id])
            resolved[case_id] = str(value) if value else None
            continue
        title = case.get("title")
        if title:
            value = db.scalar(
                "SELECT book_id FROM dim_book WHERE lower(title) = lower(?) ORDER BY book_id LIMIT 1",
                [title],
            )
            resolved[case_id] = str(value) if value else None
            continue
        resolved[case_id] = None
    return resolved


def evaluate(
    cases: list[dict[str, Any]],
    resolved: dict[str, str | None],
    features_by_id: dict[str, BookFeatures],
    thresholds: TrendThresholds,
    volume_cap: float | None,
) -> dict[str, Any]:
    """Считает полноту по кейсам и специфичность по негативным примерам."""
    results: list[dict[str, Any]] = []
    positives = 0
    hits = 0
    negatives = 0
    false_positives = 0
    coverage = 0

    for case in cases:
        case_id = str(case["case_id"])
        expected = case.get("expected_stream")
        expected_nobel = bool(case.get("expected_nobel"))
        book_id = resolved.get(case_id)
        if book_id is None or book_id not in features_by_id:
            results.append(
                {
                    "case_id": case_id,
                    "title": case.get("title"),
                    "expected_stream": expected,
                    "expected_nobel": expected_nobel,
                    "resolved_book_id": book_id,
                    "covered": False,
                    "detected_stream": None,
                    "note": case.get("note"),
                }
            )
            if expected is not None or expected_nobel:
                positives += 1
            else:
                negatives += 1
            continue

        coverage += 1
        features = features_by_id[book_id]
        signal = classify(features, thresholds, volume_cap)
        detected = signal.stream if signal is not None else None
        nobel_flagged = (
            features.discovery_source == "nobel"
            and features.z_score_30 >= thresholds.nobel_z
            and passes_noise_gate(features, thresholds)
        )
        if expected is not None:
            positives += 1
            if detected == expected:
                hits += 1
        elif expected_nobel:
            positives += 1
            if nobel_flagged:
                hits += 1
        else:
            negatives += 1
            if detected is not None:
                false_positives += 1
        results.append(
            {
                "case_id": case_id,
                "title": features.title,
                "expected_stream": expected,
                "expected_nobel": expected_nobel,
                "resolved_book_id": book_id,
                "covered": True,
                "detected_stream": detected,
                "nobel_flagged": nobel_flagged,
                "z_score_30": round(features.z_score_30, 4),
                "accel_7_30": round(features.accel_7_30, 4),
                "flags": list(signal.flags) if signal else [],
                "note": case.get("note"),
            }
        )

    recall = hits / positives if positives else 0.0
    specificity = 1 - false_positives / negatives if negatives else 1.0
    return {
        "recall": round(recall, 4),
        "specificity": round(specificity, 4),
        "balanced_accuracy": round((recall + specificity) / 2, 4),
        "hits": hits,
        "positives": positives,
        "false_positives": false_positives,
        "negatives": negatives,
        "coverage": round(coverage / len(cases), 4) if cases else 0.0,
        "cases": results,
    }


def _distance_to_defaults(thresholds: TrendThresholds) -> float:
    distance = 0.0
    for name in GRID:
        default = getattr(DEFAULT_THRESHOLDS, name)
        value = getattr(thresholds, name)
        distance += abs(value - default) / (abs(default) + 1e-9)
    return distance


def calibrate(
    cases: list[dict[str, Any]],
    resolved: dict[str, str | None],
    features: list[BookFeatures],
    volume_cap: float | None,
) -> dict[str, Any]:
    """Перебирает сетку порогов и выбирает лучший по балансу recall/specificity."""
    features_by_id = {item.book_id: item for item in features}
    names = list(GRID)
    best: tuple[float, float, float, float, TrendThresholds] | None = None
    best_metrics: dict[str, Any] | None = None
    evaluated = 0

    for values in itertools.product(*(GRID[name] for name in names)):
        thresholds = replace(DEFAULT_THRESHOLDS, **dict(zip(names, values, strict=True)))
        metrics = evaluate(cases, resolved, features_by_id, thresholds, volume_cap)
        evaluated += 1
        key = (
            metrics["balanced_accuracy"],
            metrics["recall"],
            -_distance_to_defaults(thresholds),
            metrics["specificity"],
        )
        if best is None or key > best[:4]:
            best = (*key, thresholds)
            best_metrics = metrics

    assert best is not None and best_metrics is not None
    chosen = best[4]
    return {
        "thresholds": chosen.to_dict(),
        "metrics": {key: value for key, value in best_metrics.items() if key != "cases"},
        "grid_size": evaluated,
        "cases": best_metrics["cases"],
        "defaults": DEFAULT_THRESHOLDS.to_dict(),
        "changed_from_defaults": {
            name: {"default": getattr(DEFAULT_THRESHOLDS, name), "chosen": getattr(chosen, name)}
            for name in names
            if getattr(DEFAULT_THRESHOLDS, name) != getattr(chosen, name)
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    payload = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = payload["cases"] if isinstance(payload, dict) else payload

    db = OlapDatabase(args.db, read_only=True)
    try:
        as_of = resolve_as_of(db, args.as_of)
        features = load_features(db, as_of)
        resolved = resolve_books(db, cases)
    finally:
        db.close()

    if not features:
        raise SystemExit("В снимке нет признаков: сначала соберите снимок")

    volume_cap = quantile(
        [item.mu30 for item in features if item.mu30 > 0],
        DEFAULT_THRESHOLDS.early_volume_quantile,
    )
    report = calibrate(cases, resolved, features, volume_cap)
    report.update(
        {
            "db": str(args.db),
            "as_of": as_of,
            "cases_path": str(args.cases),
            "books_scanned": len(features),
            "volume_cap": round(volume_cap, 3) if volume_cap is not None else None,
            "streams": list(STREAMS),
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Калибровка сохранена: %s", args.output)
    print(
        json.dumps(
            {key: report[key] for key in ("thresholds", "metrics", "grid_size")},
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
