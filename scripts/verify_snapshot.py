"""Контрольная проверка снимка «Звезды», OLAP-срезов и детектора трендов."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import DEMO_DB_PATH, MIN_SNAPSHOT_BOOKS, OLAP_DB_PATH  # noqa: E402
from src.olap.db import OlapDatabase  # noqa: E402
from src.olap.queries import (  # noqa: E402
    book_series,
    dice_directions,
    drill_down,
    rollup_directions,
    slice_contour,
    source_health,
    trend_ranking,
)
from src.trends import STREAMS, detect_trends  # noqa: E402

LOGGER = logging.getLogger("scripts.verify_snapshot")


def _count(db: OlapDatabase, table: str) -> int:
    return int(db.scalar(f"SELECT COUNT(*) FROM {table}") or 0)


def _verify_opinions(db: OlapDatabase) -> tuple[dict[str, Any], dict[str, bool]]:
    """Проверяет витрины мнений Этапа 3, если они заполнены."""
    books = int(db.scalar("SELECT COUNT(*) FROM mart_book_opinion") or 0)
    runs = int(db.scalar("SELECT COUNT(*) FROM opinion_run") or 0)
    reviews = int(db.scalar("SELECT COUNT(*) FROM review_raw") or 0)
    summary: dict[str, Any] = {
        "runs": runs,
        "books": books,
        "reviews": reviews,
    }
    if books == 0:
        return summary, {}

    broken_counts = int(
        db.scalar(
            """
            SELECT COUNT(*) FROM mart_book_opinion
            WHERE positive + neutral + negative <> reviews_total
            """
        )
        or 0
    )
    broken_shares = int(
        db.scalar(
            """
            SELECT COUNT(*) FROM mart_book_opinion
            WHERE reviews_total > 0
              AND abs(coalesce(positive_share, 0) + coalesce(neutral_share, 0)
                      + coalesce(negative_share, 0) - 100) > 0.5
            """
        )
        or 0
    )
    orphan_books = int(
        db.scalar(
            """
            SELECT COUNT(*) FROM mart_book_opinion AS o
            LEFT JOIN dim_book AS b ON b.book_id = o.book_id
            WHERE b.book_id IS NULL
            """
        )
        or 0
    )
    summary["books_with_reviews"] = int(
        db.scalar("SELECT COUNT(*) FROM mart_book_opinion WHERE reviews_total > 0") or 0
    )
    summary["sentiment_sources"] = {
        str(row["sentiment_source"]): int(row["n"])
        for row in db.query(
            """
            SELECT sentiment_source, COUNT(*) AS n
            FROM mart_book_opinion
            GROUP BY sentiment_source
            """
        )
    }
    checks = {
        "opinion_counts_consistent": broken_counts == 0,
        "opinion_shares_consistent": broken_shares == 0,
        "opinion_books_linked": orphan_books == 0,
    }
    return summary, checks


def _verify_explanations(db: OlapDatabase) -> tuple[dict[str, Any], dict[str, bool]]:
    """Проверяет витрины экспертного слоя Этапа 4, если они заполнены."""
    cards = int(db.scalar("SELECT COUNT(*) FROM mart_book_explain") or 0)
    runs = int(db.scalar("SELECT COUNT(*) FROM expert_run") or 0)
    facts = int(db.scalar("SELECT COUNT(*) FROM explain_fact") or 0)
    summary: dict[str, Any] = {"runs": runs, "cards": cards, "facts": facts}
    if cards == 0:
        return summary, {}

    broken_claims = int(
        db.scalar("SELECT COUNT(*) FROM mart_book_explain WHERE claims_verified <> claims_total")
        or 0
    )
    bad_external = int(
        db.scalar(
            """
            SELECT COUNT(*) FROM explain_fact
            WHERE source_kind IN ('external', 'review')
              AND (source_url IS NULL OR source_url NOT LIKE 'http%')
            """
        )
        or 0
    )
    orphan_books = int(
        db.scalar(
            """
            SELECT COUNT(*) FROM mart_book_explain AS e
            LEFT JOIN dim_book AS b ON b.book_id = e.book_id
            WHERE b.book_id IS NULL
            """
        )
        or 0
    )
    summary["with_contrast"] = int(
        db.scalar("SELECT COUNT(*) FROM mart_book_explain WHERE contrast_json IS NOT NULL") or 0
    )
    checks = {
        "explain_claims_verified": broken_claims == 0,
        "explain_external_links": bad_external == 0,
        "explain_books_linked": orphan_books == 0,
    }
    return summary, checks


def verify_snapshot(
    db: OlapDatabase,
    min_books: int,
    check_trends: bool = False,
    require_opinions: bool = False,
    require_explanations: bool = False,
) -> dict[str, Any]:
    books_with_series = int(
        db.scalar("SELECT COUNT(DISTINCT book_id) FROM fact_interest_daily") or 0
    )
    orphan_books = int(
        db.scalar(
            """
            SELECT COUNT(*) FROM fact_interest_daily AS f
            LEFT JOIN dim_book AS b ON b.book_id = f.book_id
            WHERE b.book_id IS NULL
            """
        )
        or 0
    )
    orphan_sources = int(
        db.scalar(
            """
            SELECT COUNT(*) FROM fact_interest_daily AS f
            LEFT JOIN dim_source AS s ON s.source_id = f.source_id
            WHERE s.source_id IS NULL
            """
        )
        or 0
    )

    slice_ru = slice_contour(db, "RU", limit=5)
    slice_world = slice_contour(db, "World", limit=5)

    genre = db.scalar(
        "SELECT genre FROM dim_direction WHERE genre IS NOT NULL ORDER BY genre LIMIT 1"
    )
    dice = dice_directions(db, genres=[genre], limit=5) if genre else []

    rollup = rollup_directions(db)
    rollup_levels: dict[str, int] = {}
    for row in rollup:
        level = str(row["level"])
        rollup_levels[level] = rollup_levels.get(level, 0) + 1

    direction_id = db.scalar(
        "SELECT direction_id FROM bridge_book_direction ORDER BY direction_id LIMIT 1"
    )
    drill = drill_down(db, direction_id, limit=5) if direction_id else []

    top_book = db.scalar(
        """
        SELECT book_id FROM fact_interest_daily
        GROUP BY book_id ORDER BY SUM(views_count) DESC LIMIT 1
        """
    )
    series = book_series(db, top_book) if top_book else []
    ranking = trend_ranking(db, limit=5)
    health = source_health(db)

    trend_summary: dict[str, Any] | None = None
    trend_checks: dict[str, bool] = {}
    if check_trends:
        report = detect_trends(db, write_marts=False)
        counts = report.stream_counts()
        trend_summary = {
            "as_of": report.as_of,
            "books_scanned": report.books_scanned,
            "signals": len(report.signals),
            "stream_counts": counts,
            "directions": len(report.directions),
            "nobel_cases": len(report.nobel_cases),
            "top": [
                {
                    "book_id": signal.book_id,
                    "title": signal.features.title,
                    "stream": signal.stream,
                    "score": signal.score,
                }
                for signal in report.signals[:5]
            ],
        }
        trend_checks = {
            "trend_signals": bool(report.signals),
            "trend_streams": all(counts[stream] >= 1 for stream in STREAMS),
            "trend_directions": bool(report.directions),
            "trend_nobel": bool(report.nobel_cases),
        }

    summary = {
        "books_in_dim": _count(db, "dim_book"),
        "books_with_series": books_with_series,
        "fact_rows": _count(db, "fact_interest_daily"),
        "directions": _count(db, "dim_direction"),
        "sources": _count(db, "dim_source"),
        "date_min": db.scalar("SELECT MIN(date_id) FROM fact_interest_daily"),
        "date_max": db.scalar("SELECT MAX(date_id) FROM fact_interest_daily"),
        "orphan_books": orphan_books,
        "orphan_sources": orphan_sources,
        "slice_ru_rows": len(slice_ru),
        "slice_world_rows": len(slice_world),
        "slice_ru_top": [row["title"] for row in slice_ru[:3]],
        "slice_world_top": [row["title"] for row in slice_world[:3]],
        "dice_genre": genre,
        "dice_rows": len(dice),
        "dice_top": [row["title"] for row in dice[:3]],
        "rollup_rows": len(rollup),
        "rollup_levels": rollup_levels,
        "drill_direction": direction_id,
        "drill_rows": len(drill),
        "drill_top": [row["title"] for row in drill[:3]],
        "series_book": top_book,
        "series_points": len(series),
        "ranking_rows": len(ranking),
        "ranking_top": [
            {"book_id": row["book_id"], "z_score_30": row["z_score_30"]} for row in ranking[:3]
        ],
        "source_statuses": {row["source_id"]: row["status"] for row in health},
    }
    if trend_summary is not None:
        summary["trends"] = trend_summary

    opinion_summary, opinion_checks = _verify_opinions(db)
    summary["opinions"] = opinion_summary
    if require_opinions:
        opinion_checks["opinions_present"] = opinion_summary["books"] > 0

    explain_summary, explain_checks = _verify_explanations(db)
    summary["explanations"] = explain_summary
    if require_explanations:
        explain_checks["explanations_present"] = explain_summary["cards"] >= 20

    checks = {
        "min_books": books_with_series >= min_books,
        "no_orphan_facts": orphan_books == 0 and orphan_sources == 0,
        "slice_ru": bool(slice_ru),
        "slice_world": bool(slice_world),
        "dice": bool(dice),
        "rollup_all_levels": all(
            level in rollup_levels for level in ("book", "genre", "region", "total")
        ),
        "drill_down": bool(drill),
        "book_series": len(series) >= 2,
        "trend_ranking": bool(ranking),
        **trend_checks,
        **opinion_checks,
        **explain_checks,
    }
    summary["checks"] = checks
    summary["passed"] = all(checks.values())
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка снимка и OLAP-срезов")
    parser.add_argument("--db", type=Path, default=DEMO_DB_PATH)
    parser.add_argument("--min-books", type=int, default=MIN_SNAPSHOT_BOOKS)
    parser.add_argument("--fallback", type=Path, default=OLAP_DB_PATH)
    parser.add_argument(
        "--skip-trends",
        action="store_true",
        help="Не запускать детектор трендов (только проверки Этапа 1)",
    )
    parser.add_argument(
        "--require-opinions",
        action="store_true",
        help="Требовать заполненные витрины мнений Этапа 3",
    )
    parser.add_argument(
        "--require-explanations",
        action="store_true",
        help="Требовать не менее 20 карточек экспертного слоя Этапа 4",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    path = args.db if args.db.exists() else args.fallback
    if not path.exists():
        LOGGER.error("База не найдена: %s", path)
        return 2

    db = OlapDatabase(path, read_only=True)
    try:
        summary = verify_snapshot(
            db,
            args.min_books,
            check_trends=not args.skip_trends,
            require_opinions=args.require_opinions,
            require_explanations=args.require_explanations,
        )
    finally:
        db.close()

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
