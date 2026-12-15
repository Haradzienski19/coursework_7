"""Построение и чтение кластеров книг для OLAP-витрины."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from src.config import CLUSTER_MAX_CLUSTERS, SCHEMA_VERSION
from src.nlp.cluster import SERVICE_TERMS, ClusterBook, clean_terms, cluster_books
from src.olap.db import OlapDatabase

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ClusterReport:
    run_id: str
    as_of: int
    books: int
    clusters: int
    assignments: tuple[Any, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "as_of": self.as_of,
            "schema_version": SCHEMA_VERSION,
            "books": self.books,
            "clusters": self.clusters,
            "items": [
                {
                    "cluster_id": item.cluster_id,
                    "label": item.label,
                    "top_terms": list(item.top_terms),
                    "size": len(item.book_ids),
                    "book_ids": list(item.book_ids),
                }
                for item in self.assignments
            ],
        }


def _json_list(value: object) -> list[Any]:
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value:
        return []
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def _theme_terms(value: object) -> list[str]:
    terms: list[str] = []
    for item in _json_list(value):
        if isinstance(item, dict):
            term = item.get("theme") or item.get("term") or item.get("word") or item.get("label")
            if term:
                terms.append(str(term))
        elif isinstance(item, str):
            terms.append(item)
    return terms


def _clean_label(raw: str, terms: list[str]) -> str:
    """Собирает заголовок кластера из частей, отбрасывая служебные слова."""
    parts: list[str] = []
    seen: set[str] = set()
    for chunk in raw.replace("|", "·").split("·"):
        text = chunk.strip()
        key = text.lower()
        if len(key) < 3 or key in SERVICE_TERMS or key in seen:
            continue
        if key.replace("-", "").isdigit():
            continue
        seen.add(key)
        parts.append(text)
    if parts:
        return " · ".join(parts[:3])
    return " · ".join(terms[:3])


def _cluster_books(db: OlapDatabase) -> list[ClusterBook]:
    rows = db.query(
        """
        SELECT b.book_id, b.title, b.original_language, b.first_published_year,
               COALESCE(b.quality_status, 'ok') AS quality_status,
               d.macro_region, d.genre, d.form,
               o.reviews_total, o.theme_summary, o.themes_pos_json, o.themes_neg_json,
               m.views_30, m.ru_share_30, m.world_share_30, m.stream,
               v.views_30 AS fact_views_30, v.ru_views_30, v.world_views_30
        FROM dim_book AS b
        LEFT JOIN bridge_book_direction AS bd ON bd.book_id = b.book_id
        LEFT JOIN dim_direction AS d ON d.direction_id = bd.direction_id
        LEFT JOIN mart_book_opinion AS o
          ON o.book_id = b.book_id AND o.run_id = (SELECT MAX(run_id) FROM mart_book_opinion)
        LEFT JOIN mart_book_trend AS m
          ON m.book_id = b.book_id AND m.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        LEFT JOIN (
            SELECT f.book_id,
                   SUM(f.views_count) AS views_30,
                   SUM(CASE WHEN s.contour = 'RU' THEN f.views_count ELSE 0 END) AS ru_views_30,
                   SUM(CASE WHEN s.contour = 'World' THEN f.views_count ELSE 0 END) AS world_views_30
            FROM fact_interest_daily AS f
            JOIN dim_source AS s ON s.source_id = f.source_id
            WHERE f.date_id >= (SELECT MAX(date_id) - 29 FROM fact_interest_daily)
            GROUP BY f.book_id
        ) AS v ON v.book_id = b.book_id
        WHERE COALESCE(b.quality_status, 'ok') = 'ok'
        ORDER BY b.book_id
        """
    )
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        book_id = str(row["book_id"])
        fact_views = int(row.get("fact_views_30") or 0)
        views = int(row.get("views_30") or fact_views)
        if row.get("views_30") is not None:
            ru_share = float(row.get("ru_share_30") or 0.0)
            world_share = float(row.get("world_share_30") or 0.0)
        else:
            ru_share = fact_views and int(row.get("ru_views_30") or 0) / fact_views
            world_share = fact_views and int(row.get("world_views_30") or 0) / fact_views
        entry = grouped.setdefault(
            book_id,
            {
                "title": str(row["title"]),
                "language": row.get("original_language"),
                "year": row.get("first_published_year"),
                "regions": set(),
                "genres": set(),
                "forms": set(),
                "themes": set(),
                "stream": row.get("stream"),
                "views_30": views,
                "ru_share_30": float(ru_share or 0.0),
                "world_share_30": float(world_share or 0.0),
            },
        )
        for key, field in (("macro_region", "regions"), ("genre", "genres"), ("form", "forms")):
            value = row.get(key)
            if value:
                entry[field].add(str(value))
        for value in _theme_terms(row.get("themes_pos_json")) + _theme_terms(
            row.get("themes_neg_json")
        ):
            entry["themes"].add(value)

    books: list[ClusterBook] = []
    for book_id, entry in grouped.items():
        genres = sorted(entry["genres"])
        regions = sorted(entry["regions"])
        forms = sorted(entry["forms"])
        year = entry["year"]
        decade = f"{(int(year) // 10) * 10}s" if isinstance(year, int) else ""
        parts = [
            *genres,
            *regions,
            *forms,
            *(sorted(entry["themes"])[:6]),
            str(entry["language"] or ""),
            decade,
            str(entry["stream"] or ""),
        ]
        text = " ".join(part for part in parts if part)
        fallback = " | ".join(
            item
            for item in [
                regions[0] if regions else "",
                genres[0] if genres else "",
                forms[0] if forms else "",
            ]
            if item
        )
        books.append(
            ClusterBook(
                book_id=book_id,
                title=str(entry["title"]),
                text=text,
                fallback_key=fallback,
                views_30=int(entry["views_30"]),
                ru_share_30=float(entry["ru_share_30"]),
                world_share_30=float(entry["world_share_30"]),
            )
        )
    return books


def build_clusters(
    db: OlapDatabase,
    as_of: int | None = None,
    max_clusters: int = CLUSTER_MAX_CLUSTERS,
) -> ClusterReport:
    """Считает кластеры и заменяет витрину последнего прогона."""
    resolved_as_of = as_of
    if resolved_as_of is None:
        value = db.scalar("SELECT MAX(as_of) FROM mart_book_trend")
        resolved_as_of = int(value) if value is not None else 0
    books = _cluster_books(db)
    assignments = cluster_books(books, max_clusters=max_clusters)
    run_id = f"cluster:{datetime.now().strftime('%Y%m%dT%H%M%S')}:{uuid.uuid4().hex[:6]}"

    db.execute("DELETE FROM cluster_run WHERE run_id = ?", [run_id])
    db.insert_rows(
        "cluster_run",
        [
            {
                "run_id": run_id,
                "as_of": resolved_as_of,
                "algorithm": "tfidf_kmeans",
                "books": len(books),
                "clusters": len(assignments),
                "status": "ok" if books else "degraded",
                "notes": None if books else "нет книг для кластеризации",
            }
        ],
        key_columns=["run_id"],
    )
    rows: list[dict[str, Any]] = []
    by_id = {book.book_id: book for book in books}
    for assignment in assignments:
        for book_id in assignment.book_ids:
            book = by_id.get(book_id)
            if book is None:
                continue
            rows.append(
                {
                    "run_id": run_id,
                    "as_of": resolved_as_of,
                    "cluster_id": assignment.cluster_id,
                    "label": assignment.label,
                    "top_terms": ",".join(assignment.top_terms),
                    "book_id": book_id,
                    "views_30": book.views_30,
                    "ru_share_30": book.ru_share_30,
                    "world_share_30": book.world_share_30,
                }
            )
    db.insert_rows("mart_book_cluster", rows, key_columns=["run_id", "book_id"])
    LOGGER.info("Кластеры: книг %s, кластеров %s", len(books), len(assignments))
    return ClusterReport(
        run_id=run_id,
        as_of=resolved_as_of,
        books=len(books),
        clusters=len(assignments),
        assignments=tuple(assignments),
    )


def load_clusters(db: OlapDatabase, contour: str = "all", limit: int = 200) -> dict[str, Any]:
    """Читает последний прогон кластеров и агрегирует его для витрины."""
    run_id = db.scalar("SELECT MAX(run_id) FROM cluster_run")
    if run_id is None:
        return {"run_id": None, "as_of": None, "count": 0, "clusters": []}
    as_of = db.scalar("SELECT as_of FROM cluster_run WHERE run_id = ?", [run_id])
    rows = db.query(
        """
        SELECT c.cluster_id, c.label, c.top_terms, c.book_id, c.views_30,
               c.ru_share_30, c.world_share_30, b.title,
               CASE WHEN t.book_id IS NULL THEN 0 ELSE 1 END AS in_trend
        FROM mart_book_cluster AS c
        JOIN dim_book AS b ON b.book_id = c.book_id
        LEFT JOIN (
            SELECT book_id
            FROM mart_book_trend
            WHERE run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        ) AS t ON t.book_id = c.book_id
        WHERE c.run_id = ?
          AND COALESCE(b.quality_status, 'ok') = 'ok'
        ORDER BY c.cluster_id, c.views_30 DESC
        """,
        [run_id],
    )
    buckets: dict[str, dict[str, Any]] = {}
    for row in rows:
        cluster_id = str(row["cluster_id"])
        bucket = buckets.setdefault(
            cluster_id,
            {
                "cluster_id": cluster_id,
                "label": row.get("label"),
                "top_terms": clean_terms(
                    [term for term in str(row.get("top_terms") or "").split(",") if term]
                ),
                "size": 0,
                "trend_books": 0,
                "views": 0,
                "ru_views": 0,
                "world_views": 0,
                "books": [],
            },
        )
        views = int(row.get("views_30") or 0)
        bucket["size"] = int(bucket["size"]) + 1
        bucket["trend_books"] = int(bucket["trend_books"]) + int(row.get("in_trend") or 0)
        bucket["views"] = int(bucket["views"]) + views
        bucket["ru_views"] = int(bucket["ru_views"]) + round(
            views * float(row.get("ru_share_30") or 0)
        )
        bucket["world_views"] = int(bucket["world_views"]) + round(
            views * float(row.get("world_share_30") or 0)
        )
        if len(bucket["books"]) < 12:
            bucket["books"].append(
                {
                    "book_id": str(row["book_id"]),
                    "title": str(row["title"]),
                    "views_30": views,
                    "ru_share_30": float(row.get("ru_share_30") or 0),
                    "in_trend": bool(row.get("in_trend")),
                }
            )
    clusters = list(buckets.values())
    for index, cluster in enumerate(clusters, start=1):
        terms = list(cluster.get("top_terms") or [])
        label = _clean_label(str(cluster.get("label") or ""), terms)
        if not label:
            label = " · ".join(terms[:3]) if terms else f"Читательская ниша {index}"
        cluster["label"] = label
        cluster["top_terms"] = terms
    if contour == "ru":
        clusters = [item for item in clusters if int(item["ru_views"]) > 0]
    elif contour == "world":
        clusters = [item for item in clusters if int(item["world_views"]) > 0]
    clusters = sorted(clusters, key=lambda item: (-int(item["views"]), str(item["cluster_id"])))[
        :limit
    ]
    return {
        "run_id": str(run_id),
        "as_of": int(as_of) if as_of is not None else None,
        "count": len(clusters),
        "clusters": clusters,
    }
