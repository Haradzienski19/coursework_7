"""Признаки книги на дату детекции, рассчитанные поверх дневных рядов DuckDB."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from src.olap.db import OlapDatabase
from src.olap.queries import DateLike

LOGGER = logging.getLogger(__name__)

EPSILON = 1e-9
WINDOW_DAYS_30 = 30


@dataclass(frozen=True, slots=True)
class BookFeatures:
    """Снимок метрик книги за окна 7/30/365 дней."""

    book_id: str
    title: str
    age_category: str
    first_published_year: int | None
    inception_year: int | None
    year_basis: str
    discovery_source: str
    has_ru_translation: bool

    views_7: int
    views_30: int
    views_365: int
    mu7: float
    mu30: float
    mu365: float
    sd30: float
    sd365: float
    z_score_30: float
    accel_7_30: float
    z_ru: float
    z_world: float

    max_day_30: int
    persistence_30: float
    active_days_30: int
    active_sources_30: int
    mentions_30: int
    ru_views_30: int
    world_views_30: int
    last_active_date: int | None

    @property
    def ru_share_30(self) -> float:
        total = self.ru_views_30 + self.world_views_30
        return self.ru_views_30 / total if total else 0.0

    @property
    def world_share_30(self) -> float:
        total = self.ru_views_30 + self.world_views_30
        return self.world_views_30 / total if total else 0.0

    @property
    def baseline_ratio(self) -> float:
        """Отношение годовой базы к текущей: высокое значение = давно популярна."""
        return self.mu365 / self.mu30 if self.mu30 > 0 else 0.0


FEATURE_SQL = f"""
WITH daily AS (
    SELECT
        f.book_id,
        f.date_id,
        SUM(f.views_count) AS views,
        SUM(f.mentions_count) AS mentions,
        SUM(CASE WHEN s.contour = 'RU' THEN f.views_count ELSE 0 END) AS ru_views,
        SUM(CASE WHEN s.contour = 'World' THEN f.views_count ELSE 0 END) AS world_views
    FROM fact_interest_daily AS f
    JOIN dim_source AS s ON s.source_id = f.source_id
    WHERE f.date_id <= ?
    GROUP BY f.book_id, f.date_id
),
windowed AS (
    SELECT
        book_id,
        date_id,
        views,
        mentions,
        ru_views,
        world_views,
        AVG(views) OVER w7 AS mu7,
        AVG(views) OVER w30 AS mu30,
        AVG(views) OVER w365 AS mu365,
        STDDEV_POP(views) OVER w30 AS sd30,
        STDDEV_POP(views) OVER w365 AS sd365,
        SUM(views) OVER w7 AS views_7,
        SUM(views) OVER w30 AS views_30,
        SUM(views) OVER w365 AS views_365,
        SUM(ru_views) OVER w30 AS ru_views_30,
        SUM(world_views) OVER w30 AS world_views_30,
        AVG(ru_views) OVER w30 AS ru_mu30,
        AVG(ru_views) OVER w365 AS ru_mu365,
        STDDEV_POP(ru_views) OVER w365 AS ru_sd365,
        AVG(world_views) OVER w30 AS world_mu30,
        AVG(world_views) OVER w365 AS world_mu365,
        STDDEV_POP(world_views) OVER w365 AS world_sd365,
        MAX(views) OVER w30 AS max_day_30
    FROM daily
    WINDOW
        w7 AS (
            PARTITION BY book_id ORDER BY date_id
            ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
        ),
        w30 AS (
            PARTITION BY book_id ORDER BY date_id
            ROWS BETWEEN 29 PRECEDING AND CURRENT ROW
        ),
        w365 AS (
            PARTITION BY book_id ORDER BY date_id
            ROWS BETWEEN 364 PRECEDING AND CURRENT ROW
        )
),
latest AS (
    SELECT * FROM windowed WHERE date_id = ?
),
persistence AS (
    SELECT
        book_id,
        AVG(CASE WHEN views > mu365 THEN 1.0 ELSE 0.0 END) AS persistence_30
    FROM windowed
    WHERE date_id BETWEEN ? AND ?
    GROUP BY book_id
),
activity AS (
    SELECT
        book_id,
        COUNT(DISTINCT CASE WHEN views > 0 THEN date_id END) AS active_days_30,
        SUM(mentions) AS mentions_30
    FROM daily
    WHERE date_id BETWEEN ? AND ?
    GROUP BY book_id
),
sources AS (
    SELECT
        book_id,
        COUNT(DISTINCT source_id) AS active_sources_30
    FROM fact_interest_daily
    WHERE date_id BETWEEN ? AND ? AND views_count > 0
    GROUP BY book_id
),
last_active AS (
    SELECT book_id, MAX(date_id) AS last_active_date
    FROM daily
    WHERE views > 0
    GROUP BY book_id
)
SELECT
    b.book_id,
    b.title,
    b.age_category,
    b.first_published_year,
    b.inception_year,
    b.year_basis,
    b.discovery_source,
    b.has_ru_translation,
    l.views_7,
    l.views_30,
    l.views_365,
    l.mu7,
    l.mu30,
    l.mu365,
    l.sd30,
    l.sd365,
    (l.mu30 - l.mu365) / (l.sd365 + {EPSILON}) AS z_score_30,
    (l.mu7 - l.mu30) / (l.sd30 + {EPSILON}) AS accel_7_30,
    (l.ru_mu30 - l.ru_mu365) / (l.ru_sd365 + {EPSILON}) AS z_ru,
    (l.world_mu30 - l.world_mu365) / (l.world_sd365 + {EPSILON}) AS z_world,
    l.max_day_30,
    COALESCE(p.persistence_30, 0.0) AS persistence_30,
    COALESCE(a.active_days_30, 0) AS active_days_30,
    COALESCE(s.active_sources_30, 0) AS active_sources_30,
    COALESCE(a.mentions_30, 0) AS mentions_30,
    l.ru_views_30,
    l.world_views_30,
    la.last_active_date
FROM latest AS l
JOIN dim_book AS b ON b.book_id = l.book_id
LEFT JOIN persistence AS p ON p.book_id = l.book_id
LEFT JOIN activity AS a ON a.book_id = l.book_id
LEFT JOIN sources AS s ON s.book_id = l.book_id
LEFT JOIN last_active AS la ON la.book_id = l.book_id
ORDER BY b.book_id
"""


def normalize_date_id(value: DateLike) -> int:
    """Приводит дату к ключу ``YYYYMMDD`` (принимает int, дату и строку)."""
    if value is None:
        raise ValueError("Дата детекции не может быть пустой")
    if isinstance(value, bool):
        raise TypeError("Дата не может быть логическим значением")
    if isinstance(value, int):
        return value
    if isinstance(value, datetime):
        return value.year * 10000 + value.month * 100 + value.day
    if isinstance(value, date):
        return value.year * 10000 + value.month * 100 + value.day
    if isinstance(value, str):
        cleaned = value.strip()
        for fmt in ("%Y-%m-%d", "%Y%m%d"):
            try:
                parsed = datetime.strptime(cleaned, fmt)
            except ValueError:
                continue
            return parsed.year * 10000 + parsed.month * 100 + parsed.day
        raise ValueError(f"Неподдерживаемый формат даты: {value!r}")
    raise TypeError(f"Неподдерживаемый тип даты: {type(value)!r}")


def shift_date_id(date_id: int, days: int) -> int:
    """Сдвигает ключ даты на заданное число дней."""
    parsed = datetime.strptime(str(date_id), "%Y%m%d").date()
    shifted = parsed + timedelta(days=days)
    return shifted.year * 10000 + shifted.month * 100 + shifted.day


def resolve_as_of(db: OlapDatabase, as_of: DateLike = None) -> int:
    """Дата детекции: последняя дата с ненулевой активностью."""
    if as_of is not None:
        return normalize_date_id(as_of)
    value = db.scalar("SELECT MAX(date_id) FROM fact_interest_daily WHERE views_count > 0")
    if value is None:
        value = db.scalar("SELECT MAX(date_id) FROM fact_interest_daily")
    if value is None:
        raise ValueError("В базе нет фактов: сначала соберите снимок")
    return int(value)


def load_features(db: OlapDatabase, as_of: int) -> list[BookFeatures]:
    """Считает признаки всех книг на дату ``as_of``."""
    start_30 = shift_date_id(as_of, -(WINDOW_DAYS_30 - 1))
    rows = db.query(
        FEATURE_SQL,
        [as_of, as_of, start_30, as_of, start_30, as_of, start_30, as_of],
    )
    features = [_features_from_row(row) for row in rows]
    LOGGER.info("Признаки рассчитаны: книг %s, дата %s", len(features), as_of)
    return features


def _features_from_row(row: dict[str, object]) -> BookFeatures:
    return BookFeatures(
        book_id=str(row["book_id"]),
        title=str(row["title"]),
        age_category=str(row["age_category"]),
        first_published_year=_optional_int(row["first_published_year"]),
        inception_year=_optional_int(row["inception_year"]),
        year_basis=str(row["year_basis"] or "unknown"),
        discovery_source=str(row["discovery_source"]),
        has_ru_translation=bool(row["has_ru_translation"]),
        views_7=int(row["views_7"] or 0),
        views_30=int(row["views_30"] or 0),
        views_365=int(row["views_365"] or 0),
        mu7=float(row["mu7"] or 0.0),
        mu30=float(row["mu30"] or 0.0),
        mu365=float(row["mu365"] or 0.0),
        sd30=float(row["sd30"] or 0.0),
        sd365=float(row["sd365"] or 0.0),
        z_score_30=float(row["z_score_30"] or 0.0),
        accel_7_30=float(row["accel_7_30"] or 0.0),
        z_ru=float(row["z_ru"] or 0.0),
        z_world=float(row["z_world"] or 0.0),
        max_day_30=int(row["max_day_30"] or 0),
        persistence_30=float(row["persistence_30"] or 0.0),
        active_days_30=int(row["active_days_30"] or 0),
        active_sources_30=int(row["active_sources_30"] or 0),
        mentions_30=int(row["mentions_30"] or 0),
        ru_views_30=int(row["ru_views_30"] or 0),
        world_views_30=int(row["world_views_30"] or 0),
        last_active_date=_optional_int(row["last_active_date"]),
    )


def _optional_int(value: object) -> int | None:
    return int(value) if value is not None else None
