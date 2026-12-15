"""Классификация книг по потокам интереса (Этап 2).

Правила детерминированные и объяснимые: каждое решение возвращает список
причин, по которым книга попала в поток. Никаких заранее заданных названий
или авторов в правилах нет — только метрики рядов активности и метаданные.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.trends.config import TrendThresholds
from src.trends.features import BookFeatures

STREAM_NEW = "new_wave"
STREAM_SECOND = "second_wave"
STREAM_EARLY = "rising_early"
STREAMS = (STREAM_NEW, STREAM_SECOND, STREAM_EARLY)

# Человекочитаемые подписи потоков: сырые коды (``new_wave``) остаются только в
# данных и не попадают в текст карточки или интерфейса.
STREAM_LABELS: dict[str, str] = {
    STREAM_NEW: "Новая волна",
    STREAM_SECOND: "Вторая волна",
    STREAM_EARLY: "Ранний сигнал",
}


def stream_label(stream: str | None, *, capitalized: bool = True) -> str:
    """Возвращает читаемую подпись потока для интерфейса или текста карточки."""
    if not stream:
        return "—"
    label = STREAM_LABELS.get(stream, stream)
    return label if capitalized else label.lower()


FLAG_NOBEL = "nobel_case"
FLAG_EARLY = "early_signal"
FLAG_WORLD_LEADS = "world_leads_ru"
FLAG_RU = "ru_signal"
FLAG_REPRINT = "reprint_risk"


@dataclass(frozen=True, slots=True)
class TrendSignal:
    """Одна книга, отнесённая детектором к потоку."""

    book_id: str
    stream: str
    score: float
    flags: tuple[str, ...]
    reasons: tuple[str, ...]
    features: BookFeatures

    def evidence(self) -> dict[str, object]:
        return {
            "reasons": list(self.reasons),
            "flags": list(self.flags),
            "metrics": {
                "z_score_30": round(self.features.z_score_30, 4),
                "accel_7_30": round(self.features.accel_7_30, 4),
                "z_ru": round(self.features.z_ru, 4),
                "z_world": round(self.features.z_world, 4),
                "mu30": round(self.features.mu30, 3),
                "mu365": round(self.features.mu365, 3),
                "baseline_ratio": round(self.features.baseline_ratio, 3),
                "persistence_30": round(self.features.persistence_30, 3),
                "active_days_30": self.features.active_days_30,
                "active_sources_30": self.features.active_sources_30,
                "mentions_30": self.features.mentions_30,
            },
        }


def passes_noise_gate(features: BookFeatures, thresholds: TrendThresholds) -> bool:
    """Отсекает книги без устойчивого и заметного интереса."""
    return (
        features.mu30 >= thresholds.min_daily_views
        and features.views_365 >= thresholds.min_year_views
        and features.active_days_30 >= thresholds.min_active_days_30
    )


def is_fresh_attention(features: BookFeatures, thresholds: TrendThresholds) -> bool:
    """Интерес сосредоточен в последнем месяце, а не был высоким весь год."""
    return features.baseline_ratio <= thresholds.new_baseline_ratio_max


def _is_recent_year(features: BookFeatures) -> bool:
    return (
        features.age_category == "new"
        and features.year_basis in ("publication", "inception")
        and features.first_published_year is not None
    )


def _world_leads_ru(features: BookFeatures, thresholds: TrendThresholds) -> bool:
    return (
        features.z_world >= thresholds.world_z_min
        and features.z_world - features.z_ru >= thresholds.world_ru_gap
    )


def classify(
    features: BookFeatures,
    thresholds: TrendThresholds,
    volume_cap: float | None = None,
) -> TrendSignal | None:
    """Определяет основной поток книги или возвращает ``None``."""
    if not passes_noise_gate(features, thresholds):
        return None

    reasons: list[str] = [
        f"mu30={features.mu30:.2f} (порог {thresholds.min_daily_views})",
        f"active_days_30={features.active_days_30} (порог {thresholds.min_active_days_30})",
    ]
    flags: list[str] = []

    if features.discovery_source == "nobel" and features.z_score_30 >= thresholds.nobel_z:
        flags.append(FLAG_NOBEL)
        reasons.append(f"нобелевский источник, z_30={features.z_score_30:.2f}")

    early_volume_ok = volume_cap is None or features.mu30 <= volume_cap
    if (
        features.accel_7_30 >= thresholds.early_accel
        and features.z_score_30 >= thresholds.early_z_min
    ):
        flags.append(FLAG_EARLY)

    if _world_leads_ru(features, thresholds):
        flags.append(FLAG_WORLD_LEADS)

    if features.ru_share_30 >= 0.5 and features.ru_views_30 > 0:
        flags.append(FLAG_RU)

    is_recent = _is_recent_year(features)
    fresh = is_fresh_attention(features, thresholds)
    if is_recent and not fresh:
        flags.append(FLAG_REPRINT)
        reasons.append(f"год свежий, но baseline_ratio={features.baseline_ratio:.2f}")

    score = max(features.z_score_30, 0.0) + 0.5 * max(features.accel_7_30, 0.0)
    if FLAG_NOBEL in flags:
        score += 0.2
    if features.mentions_30 > 0:
        score += 0.1
    if FLAG_RU in flags:
        score += 0.1

    stream: str | None = None
    if (
        is_recent
        and fresh
        and features.z_score_30 >= thresholds.new_z
        and features.accel_7_30 >= thresholds.new_accel
    ):
        stream = STREAM_NEW
        reasons.extend(
            [
                f"новинка: год={features.first_published_year} "
                f"({features.year_basis}), возраст <= 2 лет",
                f"z_30={features.z_score_30:.2f} >= {thresholds.new_z}",
                f"accel={features.accel_7_30:.2f} >= {thresholds.new_accel}",
                f"baseline_ratio={features.baseline_ratio:.2f} <= "
                f"{thresholds.new_baseline_ratio_max}",
            ]
        )
    elif (
        features.age_category in ("classic", "backlist")
        and features.z_score_30 >= thresholds.classic_z
        and features.persistence_30 >= thresholds.persistence_min
    ):
        stream = STREAM_SECOND
        reasons.extend(
            [
                f"возраст={features.age_category}",
                f"z_30={features.z_score_30:.2f} >= {thresholds.classic_z}",
                f"persistence={features.persistence_30:.2f} >= {thresholds.persistence_min}",
            ]
        )
    elif (
        features.accel_7_30 >= thresholds.early_accel
        and features.z_score_30 >= thresholds.early_z_min
        and features.z_score_30 < thresholds.early_z_max
        and _world_leads_ru(features, thresholds)
        and early_volume_ok
    ):
        stream = STREAM_EARLY
        reasons.extend(
            [
                f"accel={features.accel_7_30:.2f} >= {thresholds.early_accel}",
                f"z_30={features.z_score_30:.2f} в диапазоне "
                f"[{thresholds.early_z_min}; {thresholds.early_z_max})",
                f"мир опережает RU: z_world={features.z_world:.2f}, z_ru={features.z_ru:.2f}",
            ]
        )

    if stream is None:
        return None
    return TrendSignal(
        book_id=features.book_id,
        stream=stream,
        score=round(score, 4),
        flags=tuple(flags),
        reasons=tuple(reasons),
        features=features,
    )
