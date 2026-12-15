"""Агрегация трендовых книг до направлений (регион, жанр, форма)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from src.olap.db import OlapDatabase
from src.trends.classifier import TrendSignal
from src.trends.config import TrendThresholds

TOP_BOOKS_LIMIT = 5


@dataclass(frozen=True, slots=True)
class DirectionTrend:
    """Тренд направления, собранный из трендовых книг."""

    direction_id: str
    macro_region: str | None
    genre: str | None
    form: str | None
    score: float
    trend_books: int
    avg_z: float
    ru_views: int
    world_views: int
    top_book_ids: tuple[str, ...]
    rank: int = 0

    def to_row(self, run_id: str, as_of: int) -> dict[str, object]:
        return {
            "run_id": run_id,
            "as_of": as_of,
            "direction_id": self.direction_id,
            "score": self.score,
            "trend_books": self.trend_books,
            "avg_z": self.avg_z,
            "ru_views": self.ru_views,
            "world_views": self.world_views,
            "top_book_ids": ",".join(self.top_book_ids),
            "rank": self.rank,
        }


def aggregate_directions(
    db: OlapDatabase,
    signals: Iterable[TrendSignal],
    thresholds: TrendThresholds,
) -> list[DirectionTrend]:
    """Сворачивает сигналы книг в направления и ранжирует их."""
    signal_list = list(signals)
    if not signal_list:
        return []
    by_book = {signal.book_id: signal for signal in signal_list}
    placeholders = ", ".join("?" for _ in by_book)
    rows = db.query(
        f"""
        SELECT bd.book_id, bd.direction_id, bd.weight,
               d.macro_region, d.genre, d.form
        FROM bridge_book_direction AS bd
        JOIN dim_direction AS d ON d.direction_id = bd.direction_id
        WHERE bd.book_id IN ({placeholders})
        """,
        list(by_book),
    )

    buckets: dict[str, dict[str, object]] = {}
    for row in rows:
        direction_id = str(row["direction_id"])
        bucket = buckets.setdefault(
            direction_id,
            {
                "macro_region": row["macro_region"],
                "genre": row["genre"],
                "form": row["form"],
                "score": 0.0,
                "z_sum": 0.0,
                "weight_sum": 0.0,
                "ru_views": 0,
                "world_views": 0,
                "books": {},
            },
        )
        signal = by_book[str(row["book_id"])]
        weight = float(row["weight"] or 1.0)
        bucket["score"] = float(bucket["score"]) + weight * signal.score
        bucket["z_sum"] = float(bucket["z_sum"]) + weight * signal.features.z_score_30
        bucket["weight_sum"] = float(bucket["weight_sum"]) + weight
        bucket["ru_views"] = int(bucket["ru_views"]) + signal.features.ru_views_30
        bucket["world_views"] = int(bucket["world_views"]) + signal.features.world_views_30
        books: dict[str, float] = bucket["books"]  # type: ignore[assignment]
        books[signal.book_id] = max(books.get(signal.book_id, 0.0), signal.score)

    trends: list[DirectionTrend] = []
    for direction_id, bucket in buckets.items():
        books = bucket["books"]
        assert isinstance(books, dict)
        trend_books = len(books)
        score = round(float(bucket["score"]), 4)
        if trend_books < thresholds.direction_min_books and (
            score < thresholds.direction_single_score
        ):
            continue
        weight_sum = float(bucket["weight_sum"]) or 1.0
        top_books = tuple(
            book_id for book_id, _ in sorted(books.items(), key=lambda item: (-item[1], item[0]))
        )[:TOP_BOOKS_LIMIT]
        trends.append(
            DirectionTrend(
                direction_id=direction_id,
                macro_region=bucket["macro_region"],  # type: ignore[arg-type]
                genre=bucket["genre"],  # type: ignore[arg-type]
                form=bucket["form"],  # type: ignore[arg-type]
                score=score,
                trend_books=trend_books,
                avg_z=round(float(bucket["z_sum"]) / weight_sum, 4),
                ru_views=int(bucket["ru_views"]),
                world_views=int(bucket["world_views"]),
                top_book_ids=top_books,
            )
        )

    trends.sort(key=lambda item: (-item.score, item.direction_id))
    return [
        DirectionTrend(
            direction_id=item.direction_id,
            macro_region=item.macro_region,
            genre=item.genre,
            form=item.form,
            score=item.score,
            trend_books=item.trend_books,
            avg_z=item.avg_z,
            ru_views=item.ru_views,
            world_views=item.world_views,
            top_book_ids=item.top_book_ids,
            rank=index,
        )
        for index, item in enumerate(trends, start=1)
    ]
