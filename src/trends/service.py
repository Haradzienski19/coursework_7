"""Оркестрация детектора: признаки -> классификация -> направления -> витрины."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.olap.db import OlapDatabase
from src.olap.queries import DateLike
from src.trends.classifier import STREAMS, TrendSignal, classify, passes_noise_gate
from src.trends.config import DEFAULT_THRESHOLDS, TrendThresholds
from src.trends.directions import DirectionTrend, aggregate_directions
from src.trends.features import BookFeatures, load_features, resolve_as_of

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class NobelCase:
    """Нобелевская книга с аномальным интересом (флаг-оверлей)."""

    book_id: str
    title: str
    z_score_30: float
    accel_7_30: float
    views_30: int
    stream: str | None


@dataclass(frozen=True, slots=True)
class TrendReport:
    """Результат одного прогона детектора."""

    run_id: str
    as_of: int
    thresholds: TrendThresholds
    books_scanned: int
    signals: tuple[TrendSignal, ...]
    directions: tuple[DirectionTrend, ...]
    nobel_cases: tuple[NobelCase, ...]
    stats: dict[str, Any]

    def stream_counts(self) -> dict[str, int]:
        counts = dict.fromkeys(STREAMS, 0)
        for signal in self.signals:
            counts[signal.stream] = counts.get(signal.stream, 0) + 1
        return counts

    def to_dict(self, top: int | None = None) -> dict[str, Any]:
        signals = self.signals if top is None else self.signals[:top]
        directions = self.directions if top is None else self.directions[:top]
        return {
            "run_id": self.run_id,
            "as_of": self.as_of,
            "thresholds": self.thresholds.to_dict(),
            "stats": self.stats,
            "stream_counts": self.stream_counts(),
            "signals": [
                {
                    "rank": rank,
                    "book_id": signal.book_id,
                    "title": signal.features.title,
                    "stream": signal.stream,
                    "score": signal.score,
                    "age_category": signal.features.age_category,
                    "first_published_year": signal.features.first_published_year,
                    "z_score_30": round(signal.features.z_score_30, 4),
                    "accel_7_30": round(signal.features.accel_7_30, 4),
                    "views_30": signal.features.views_30,
                    "ru_share_30": round(signal.features.ru_share_30, 3),
                    "flags": list(signal.flags),
                    "reasons": list(signal.reasons),
                }
                for rank, signal in enumerate(signals, start=1)
            ],
            "directions": [
                {
                    "rank": direction.rank,
                    "direction_id": direction.direction_id,
                    "macro_region": direction.macro_region,
                    "genre": direction.genre,
                    "form": direction.form,
                    "score": direction.score,
                    "trend_books": direction.trend_books,
                    "avg_z": direction.avg_z,
                    "ru_views": direction.ru_views,
                    "world_views": direction.world_views,
                    "top_book_ids": list(direction.top_book_ids),
                }
                for direction in directions
            ],
            "nobel_cases": [
                {
                    "book_id": case.book_id,
                    "title": case.title,
                    "z_score_30": round(case.z_score_30, 4),
                    "accel_7_30": round(case.accel_7_30, 4),
                    "views_30": case.views_30,
                    "stream": case.stream,
                }
                for case in self.nobel_cases
            ],
        }


def quantile(values: list[float], level: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = level * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _new_run_id() -> str:
    return f"trend:{datetime.now().strftime('%Y%m%dT%H%M%S')}:{uuid.uuid4().hex[:6]}"


def _signal_row(run_id: str, as_of: int, rank: int, signal: TrendSignal) -> dict[str, Any]:
    features = signal.features
    return {
        "run_id": run_id,
        "as_of": as_of,
        "book_id": signal.book_id,
        "stream": signal.stream,
        "score": signal.score,
        "z_score_30": features.z_score_30,
        "accel_7_30": features.accel_7_30,
        "views_30": features.views_30,
        "views_365": features.views_365,
        "ru_share_30": round(features.ru_share_30, 6),
        "world_share_30": round(features.world_share_30, 6),
        "rank": rank,
        "flags": ",".join(signal.flags),
        "evidence_json": json.dumps(signal.evidence(), ensure_ascii=False),
    }


def _nobel_cases(
    features: list[BookFeatures],
    signals: list[TrendSignal],
    thresholds: TrendThresholds,
) -> tuple[NobelCase, ...]:
    streams = {signal.book_id: signal.stream for signal in signals}
    cases = [
        NobelCase(
            book_id=item.book_id,
            title=item.title,
            z_score_30=item.z_score_30,
            accel_7_30=item.accel_7_30,
            views_30=item.views_30,
            stream=streams.get(item.book_id),
        )
        for item in features
        if item.discovery_source == "nobel"
        and item.z_score_30 >= thresholds.nobel_z
        and passes_noise_gate(item, thresholds)
    ]
    cases.sort(key=lambda case: (-case.z_score_30, case.book_id))
    return tuple(cases)


def detect_trends(
    db: OlapDatabase,
    thresholds: TrendThresholds | None = None,
    as_of: DateLike = None,
    run_id: str | None = None,
    write_marts: bool = True,
) -> TrendReport:
    """Запускает детектор на снимке и (опционально) пишет витрины."""
    settings = thresholds or DEFAULT_THRESHOLDS
    detection_date = resolve_as_of(db, as_of)
    features = load_features(db, detection_date)
    if not features:
        raise ValueError("Нет признаков для детекции: проверьте снимок")

    volume_cap = quantile(
        [item.mu30 for item in features if item.mu30 > 0],
        settings.early_volume_quantile,
    )
    signals = [
        signal for item in features if (signal := classify(item, settings, volume_cap)) is not None
    ]
    signals.sort(
        key=lambda item: (
            -item.score,
            -item.features.z_score_30,
            -item.features.accel_7_30,
            item.book_id,
        )
    )
    directions = aggregate_directions(db, signals, settings)
    nobel = _nobel_cases(features, signals, settings)

    run = run_id or _new_run_id()
    stats: dict[str, Any] = {
        "books_scanned": len(features),
        "books_passed_gate": sum(1 for item in features if passes_noise_gate(item, settings)),
        "signals": len(signals),
        "directions": len(directions),
        "nobel_cases": len(nobel),
        "stream_counts": dict.fromkeys(STREAMS, 0),
        "early_volume_cap": round(volume_cap, 3) if volume_cap is not None else None,
    }
    for signal in signals:
        stats["stream_counts"][signal.stream] += 1

    LOGGER.info(
        "Тренды на %s: сигналов %s, направлений %s, нобелевских кейсов %s",
        detection_date,
        len(signals),
        len(directions),
        len(nobel),
    )

    report = TrendReport(
        run_id=run,
        as_of=detection_date,
        thresholds=settings,
        books_scanned=len(features),
        signals=tuple(signals),
        directions=tuple(directions),
        nobel_cases=nobel,
        stats=stats,
    )
    if write_marts:
        write_report(db, report)
    return report


def write_report(db: OlapDatabase, report: TrendReport) -> None:
    """Заменяет витрины прогона (идемпотентно по ``run_id``)."""
    db.execute("DELETE FROM mart_book_trend WHERE run_id = ?", [report.run_id])
    db.execute("DELETE FROM mart_direction_trend WHERE run_id = ?", [report.run_id])
    db.insert_rows(
        "trend_run",
        [
            {
                "run_id": report.run_id,
                "as_of": report.as_of,
                "thresholds": json.dumps(report.thresholds.to_dict(), ensure_ascii=False),
                "books_scanned": report.books_scanned,
                "signals": len(report.signals),
                "status": "ok",
                "notes": None,
            }
        ],
        key_columns=["run_id"],
    )
    db.insert_rows(
        "mart_book_trend",
        [
            _signal_row(report.run_id, report.as_of, rank, signal)
            for rank, signal in enumerate(report.signals, start=1)
        ],
        key_columns=["run_id", "book_id"],
    )
    db.insert_rows(
        "mart_direction_trend",
        [direction.to_row(report.run_id, report.as_of) for direction in report.directions],
        key_columns=["run_id", "direction_id"],
    )
