"""Пороговые значения детектора трендов (Этап 2).

Пороги зафиксированы по результатам калибровки на снимке 800 книг
(23 контрольных кейса, `data/trend_calibration.json`) и совпадают со
значениями по умолчанию.

Семантика двух порогов ускорения:
- `new_accel` задаёт нижнюю границу для `new_wave`: месячная волна новинки
  могла достичь пика внутри 30-дневного окна, поэтому допускается небольшое
  отрицательное ускорение последней недели (пик не обвалился больше чем на
  одно стандартное отклонение);
- `early_accel` задаёт положительное ускорение последней недели для
  `rising_early` — свежий сигнал «вскоре взлетит».
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


@dataclass(frozen=True, slots=True)
class TrendThresholds:
    """Единый набор порогов для классификации потоков."""

    min_daily_views: float = 5.0
    min_year_views: int = 500
    min_active_days_30: int = 10

    new_z: float = 1.2
    new_accel: float = -1.0
    new_baseline_ratio_max: float = 0.5

    classic_z: float = 1.5
    persistence_min: float = 0.5

    early_accel: float = 0.9
    early_z_min: float = 0.3
    early_z_max: float = 2.0
    world_z_min: float = 0.8
    world_ru_gap: float = 0.25
    early_volume_quantile: float = 0.95

    nobel_z: float = 0.3

    direction_min_books: int = 2
    direction_single_score: float = 3.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> TrendThresholds:
        """Создаёт пороги из словаря, игнорируя неизвестные ключи."""
        known = {field.name for field in fields(cls)}
        return cls(**{key: value for key, value in values.items() if key in known})


DEFAULT_THRESHOLDS = TrendThresholds()
