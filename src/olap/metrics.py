"""Расчёт Z_30 и A_7/30 по дневным рядам интереса."""

from __future__ import annotations

import logging

from src.olap.db import OlapDatabase

LOGGER = logging.getLogger(__name__)

EPSILON = 1e-9

METRICS_SQL = """
WITH daily AS (
    SELECT
        book_id,
        date_id,
        SUM(views_count)::DOUBLE AS views
    FROM fact_interest_daily
    GROUP BY book_id, date_id
),
stats AS (
    SELECT
        book_id,
        date_id,
        AVG(views) OVER w7 AS mu7,
        AVG(views) OVER w30 AS mu30,
        AVG(views) OVER w365 AS mu365,
        STDDEV_POP(views) OVER w30 AS sd30,
        STDDEV_POP(views) OVER w365 AS sd365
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
)
SELECT
    book_id,
    date_id,
    (mu30 - mu365) / (sd365 + ?) AS z_score_30,
    (mu7 - mu30) / (sd30 + ?) AS accel_7_30
FROM stats
"""


def compute_interest_metrics(db: OlapDatabase, epsilon: float = EPSILON) -> int:
    """Материализует Z_30 и A_7/30 в таблице фактов.

    Метрики считаются по суммарному дневному ряду книги (все источники),
    а затем проставляются во все строки факта за эту дату.
    """
    db.execute(
        f"CREATE OR REPLACE TEMP TABLE metric_calc AS {METRICS_SQL}",
        [epsilon, epsilon],
    )
    updated = db.scalar("SELECT COUNT(*) FROM metric_calc") or 0
    db.execute(
        """
        UPDATE fact_interest_daily AS f
        SET z_score_30 = m.z_score_30,
            accel_7_30 = m.accel_7_30
        FROM metric_calc AS m
        WHERE f.book_id = m.book_id AND f.date_id = m.date_id
        """
    )
    db.execute("DROP TABLE IF EXISTS metric_calc")
    LOGGER.info("Метрики Z_30 и A_7/30 рассчитаны для %s точек", updated)
    return int(updated)


def book_metrics(db: OlapDatabase, book_id: str) -> list[dict[str, object]]:
    """Возвращает дневные метрики книги для проверки и витрины."""
    return db.query(
        """
        SELECT date_id, MAX(z_score_30) AS z_score_30, MAX(accel_7_30) AS accel_7_30
        FROM fact_interest_daily
        WHERE book_id = ?
        GROUP BY date_id
        ORDER BY date_id
        """,
        [book_id],
    )
