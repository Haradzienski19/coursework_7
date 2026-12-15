"""Доступ к витринам снимка для REST API (только чтение)."""

from __future__ import annotations

import json
from typing import Any

from src.config import NOBEL_LAUREATES_PATH, SNAPSHOT_MANIFEST_PATH
from src.olap.db import OlapDatabase
from src.olap.origin import classify_origin, origin_label
from src.trends import STREAM_EARLY, STREAM_NEW, STREAM_SECOND, relevance
from src.utils.urls import clean_label, normalize_url

NOW_STREAMS: tuple[str, ...] = (STREAM_NEW, STREAM_SECOND)
RISING_STREAMS: tuple[str, ...] = (STREAM_EARLY,)

_COUNT_TABLES = (
    "dim_book",
    "dim_author",
    "dim_direction",
    "dim_source",
    "fact_interest_daily",
    "stg_candidate",
    "review_raw",
)


def _latest_run_id(db: OlapDatabase, table: str) -> str | None:
    value = db.scalar(f"SELECT MAX(run_id) FROM {table}")
    return str(value) if value is not None else None


def _row_run_info(db: OlapDatabase, table: str) -> dict[str, Any] | None:
    run_id = _latest_run_id(db, table)
    if run_id is None:
        return None
    rows = db.query(
        f"SELECT run_id, as_of, status FROM {table} WHERE run_id = ?",
        [run_id],
    )
    if not rows:
        return {"run_id": run_id, "as_of": None, "status": None}
    row = rows[0]
    return {
        "run_id": str(row["run_id"]),
        "as_of": int(row["as_of"]) if row["as_of"] is not None else None,
        "status": row.get("status"),
    }


def load_snapshot_manifest() -> dict[str, Any] | None:
    if not SNAPSHOT_MANIFEST_PATH.exists():
        return None
    try:
        parsed = json.loads(SNAPSHOT_MANIFEST_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return parsed if isinstance(parsed, dict) else None


def load_meta(db: OlapDatabase, db_path: str, live_enabled: bool) -> dict[str, Any]:
    counts = {
        table: int(db.scalar(f"SELECT COUNT(*) FROM {table}") or 0) for table in _COUNT_TABLES
    }
    for table in ("mart_book_trend", "mart_book_opinion", "mart_book_explain"):
        run_id = _latest_run_id(db, table)
        counts[table] = (
            int(db.scalar(f"SELECT COUNT(*) FROM {table} WHERE run_id = ?", [run_id]) or 0)
            if run_id is not None
            else 0
        )
    counts["books_published"] = int(
        db.scalar("SELECT COUNT(*) FROM dim_book WHERE COALESCE(quality_status, 'ok') = 'ok'") or 0
    )
    counts["books_excluded"] = max(0, counts.get("dim_book", 0) - counts["books_published"])
    counts["books_ru_language"] = int(
        db.scalar(
            "SELECT COUNT(*) FROM dim_book "
            "WHERE COALESCE(quality_status, 'ok') = 'ok' "
            "AND LOWER(COALESCE(original_language, '')) LIKE '%русск%'"
        )
        or 0
    )
    counts["books_ru_wikipedia"] = int(
        db.scalar(
            "SELECT COUNT(*) FROM dim_book "
            "WHERE COALESCE(quality_status, 'ok') = 'ok' AND wikipedia_url_ru IS NOT NULL"
        )
        or 0
    )
    cluster_run = db.scalar("SELECT MAX(run_id) FROM cluster_run")
    counts["clusters"] = (
        int(
            db.scalar(
                "SELECT COUNT(DISTINCT cluster_id) FROM mart_book_cluster WHERE run_id = ?",
                [cluster_run],
            )
            or 0
        )
        if cluster_run is not None
        else 0
    )
    trends = _row_run_info(db, "trend_run")
    opinions = _row_run_info(db, "opinion_run")
    explanations = _row_run_info(db, "expert_run")
    as_of = None
    for info in (explanations, trends, opinions):
        if info and info.get("as_of") is not None:
            as_of = info["as_of"]
            break

    etl_run_id = db.scalar("SELECT MAX(run_id) FROM source_status")
    sources = (
        db.query(
            "SELECT run_id, source_id, status, requests, errors, message "
            "FROM source_status WHERE run_id = ? ORDER BY source_id",
            [etl_run_id],
        )
        if etl_run_id is not None
        else []
    )
    return {
        "db_path": db_path,
        "as_of": as_of,
        "counts": counts,
        "trends": trends,
        "opinions": opinions,
        "explanations": explanations,
        "sources": sources,
        "snapshot": load_snapshot_manifest(),
        "live_enabled": live_enabled,
    }


def _opinion_json_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "reviews_total": int(row.get("reviews_total") or 0),
        "positive_share": float(row.get("positive_share") or 0.0),
        "neutral_share": float(row.get("neutral_share") or 0.0),
        "negative_share": float(row.get("negative_share") or 0.0),
        "theme_summary": row.get("theme_summary"),
        "sentiment_source": row.get("sentiment_source"),
        "coverage_note": row.get("coverage_note"),
        "sources": [str(item) for item in _loads_list(row.get("sources_json"))],
    }


def load_trend_books(
    db: OlapDatabase,
    streams: tuple[str, ...],
    limit: int,
    contour: str = "all",
) -> list[dict[str, Any]]:
    placeholders = ", ".join("?" for _ in streams)
    conditions = [
        "m.run_id = (SELECT MAX(run_id) FROM mart_book_trend)",
        f"m.stream IN ({placeholders})",
        "COALESCE(b.quality_status, 'ok') = 'ok'",
    ]
    params: list[Any] = [*streams]
    order = "m.rank"
    if contour == "ru":
        conditions.append("COALESCE(m.ru_share_30, 0) > 0")
        order = "m.views_30 * m.ru_share_30 DESC, m.rank"
    elif contour == "world":
        conditions.append("COALESCE(m.world_share_30, 0) > 0")
        order = "m.views_30 * m.world_share_30 DESC, m.rank"
    where = " AND ".join(conditions)
    rows = db.query(
        f"""
        SELECT m.book_id, m.stream, m.score, m.rank, m.z_score_30, m.accel_7_30,
               m.views_30, m.views_365, m.ru_share_30, m.world_share_30, m.flags,
               m.evidence_json,
               b.title, b.first_published_year, b.age_category, b.original_language,
               b.has_ru_translation, b.discovery_source,
               a.name AS author_name,
               o.reviews_total, o.positive_share, o.neutral_share, o.negative_share,
               o.theme_summary, o.sentiment_source, o.coverage_note, o.sources_json,
               (e.book_id IS NOT NULL) AS has_explain
        FROM mart_book_trend AS m
        JOIN dim_book AS b ON b.book_id = m.book_id
        LEFT JOIN dim_author AS a ON a.author_id = b.author_id
        LEFT JOIN mart_book_opinion AS o
          ON o.book_id = m.book_id AND o.run_id = (SELECT MAX(run_id) FROM mart_book_opinion)
        LEFT JOIN mart_book_explain AS e
          ON e.book_id = m.book_id AND e.run_id = (SELECT MAX(run_id) FROM mart_book_explain)
        WHERE {where}
        ORDER BY {order}
        LIMIT ?
        """,
        [*params, limit],
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        opinions = None
        if row.get("reviews_total") is not None:
            opinions = _opinion_json_fields(row)
        views_30 = _opt_int(row.get("views_30")) or 0
        ru_share = _opt_float(row.get("ru_share_30")) or 0.0
        world_share = _opt_float(row.get("world_share_30")) or 0.0
        evidence = _loads_dict(row.get("evidence_json")) or {}
        origin = classify_origin(
            row.get("original_language"),
            bool(row.get("has_ru_translation")),
            row.get("discovery_source"),
        )
        item = {
            "book_id": str(row["book_id"]),
            "title": str(row["title"]),
            "author": clean_label(row.get("author_name")),
            "stream": str(row["stream"]),
            "rank": row.get("rank"),
            "score": float(row["score"] or 0.0),
            "z_score_30": _opt_float(row.get("z_score_30")),
            "accel_7_30": _opt_float(row.get("accel_7_30")),
            "views_30": _opt_int(row.get("views_30")),
            "views_365": _opt_int(row.get("views_365")),
            "ru_views_30": round(views_30 * ru_share),
            "world_views_30": round(views_30 * world_share),
            "ru_share_30": _opt_float(row.get("ru_share_30")),
            "world_share_30": _opt_float(row.get("world_share_30")),
            "first_published_year": _opt_int(row.get("first_published_year")),
            "age_category": row.get("age_category"),
            "origin": origin,
            "origin_label": origin_label(origin),
            "flags": [flag for flag in str(row.get("flags") or "").split(",") if flag],
            "reasons": [str(reason) for reason in evidence.get("reasons", [])][:4],
            "has_explain": bool(row.get("has_explain")),
            "opinion": opinions,
        }
        items.append(relevance.attach_relevance(item))
    return items


DIRECTION_COUNTERS_SQL = """
    (
        SELECT COUNT(*)
        FROM bridge_book_direction AS bd
        JOIN dim_book AS b ON b.book_id = bd.book_id
        WHERE bd.direction_id = m.direction_id
          AND COALESCE(b.quality_status, 'ok') = 'ok'
    ) AS books_total,
    (
        SELECT COUNT(DISTINCT t.book_id)
        FROM bridge_book_direction AS bd
        JOIN mart_book_trend AS t
          ON t.book_id = bd.book_id
         AND t.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        JOIN dim_book AS b ON b.book_id = bd.book_id
        WHERE bd.direction_id = m.direction_id
          AND COALESCE(b.quality_status, 'ok') = 'ok'
    ) AS trend_books,
    (
        SELECT COUNT(DISTINCT t.book_id)
        FROM bridge_book_direction AS bd
        JOIN mart_book_trend AS t
          ON t.book_id = bd.book_id
         AND t.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        JOIN dim_book AS b ON b.book_id = bd.book_id
        WHERE bd.direction_id = m.direction_id
          AND COALESCE(b.quality_status, 'ok') = 'ok'
          AND COALESCE(t.ru_share_30, 0) > 0
    ) AS ru_books,
    (
        SELECT COUNT(DISTINCT t.book_id)
        FROM bridge_book_direction AS bd
        JOIN mart_book_trend AS t
          ON t.book_id = bd.book_id
         AND t.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        JOIN dim_book AS b ON b.book_id = bd.book_id
        WHERE bd.direction_id = m.direction_id
          AND COALESCE(b.quality_status, 'ok') = 'ok'
          AND COALESCE(t.world_share_30, 0) > 0
    ) AS world_books
"""


def load_directions(db: OlapDatabase, limit: int, contour: str = "all") -> list[dict[str, Any]]:
    conditions = ["m.run_id = (SELECT MAX(run_id) FROM mart_direction_trend)"]
    order = "m.rank"
    if contour == "ru":
        conditions.append("COALESCE(m.ru_views, 0) > 0")
        order = "m.ru_views DESC, m.rank"
    elif contour == "world":
        conditions.append("COALESCE(m.world_views, 0) > 0")
        order = "m.world_views DESC, m.rank"
    where = " AND ".join(conditions)
    rows = db.query(
        f"""
        SELECT m.direction_id, m.score, m.avg_z, m.ru_views, m.world_views,
               m.top_book_ids, m.rank,
               d.macro_region, d.genre, d.form, d.tag,
               {DIRECTION_COUNTERS_SQL}
        FROM mart_direction_trend AS m
        LEFT JOIN dim_direction AS d ON d.direction_id = m.direction_id
        WHERE {where}
        ORDER BY {order}
        LIMIT ?
        """,
        [limit],
    )
    return [_direction_from_row(row) for row in rows]


def load_direction(db: OlapDatabase, direction_id: str) -> dict[str, Any] | None:
    rows = db.query(
        f"""
        SELECT m.direction_id, m.score, m.avg_z, m.ru_views, m.world_views,
               m.top_book_ids, m.rank,
               d.macro_region, d.genre, d.form, d.tag,
               {DIRECTION_COUNTERS_SQL}
        FROM mart_direction_trend AS m
        LEFT JOIN dim_direction AS d ON d.direction_id = m.direction_id
        WHERE m.run_id = (SELECT MAX(run_id) FROM mart_direction_trend)
          AND m.direction_id = ?
        """,
        [direction_id],
    )
    return _direction_from_row(rows[0]) if rows else None


def _direction_from_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "direction_id": str(row["direction_id"]),
        "macro_region": row.get("macro_region"),
        "genre": row.get("genre"),
        "form": row.get("form"),
        "tag": row.get("tag"),
        "score": float(row.get("score") or 0.0),
        "trend_books": int(row.get("trend_books") or 0),
        "books_total": int(row.get("books_total") or 0),
        "ru_books": int(row.get("ru_books") or 0),
        "world_books": int(row.get("world_books") or 0),
        "rank": _opt_int(row.get("rank")),
        "avg_z": _opt_float(row.get("avg_z")),
        "ru_views": _opt_int(row.get("ru_views")),
        "world_views": _opt_int(row.get("world_views")),
        "top_book_ids": _split_ids(row.get("top_book_ids")),
    }


def _laureates_by_author() -> dict[str, dict[str, Any]]:
    """Читает сохранённый список лауреатов и индексирует его по QID автора."""
    if not NOBEL_LAUREATES_PATH.exists():
        return {}
    try:
        payload = json.loads(NOBEL_LAUREATES_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    if not isinstance(payload, list):
        return {}
    mapping: dict[str, dict[str, Any]] = {}
    for laureate in payload:
        if not isinstance(laureate, dict):
            continue
        qid = laureate.get("wikidata_id")
        if not qid:
            continue
        mapping[f"wd:{qid}"] = laureate
        mapping.setdefault(str(qid), laureate)
    return mapping


def load_nobel_books(
    db: OlapDatabase,
    limit: int,
    include_incomplete: bool = False,
) -> list[dict[str, Any]]:
    rows = db.query(
        """
        SELECT b.book_id, b.title, b.first_published_year, b.wikipedia_url_ru,
               b.wikipedia_url_en, b.original_language, b.author_id,
               a.name AS author_name,
               m.stream, m.z_score_30, m.accel_7_30, m.views_30,
               o.reviews_total, o.positive_share, o.neutral_share, o.negative_share,
               o.theme_summary, o.sentiment_source, o.coverage_note, o.sources_json,
               (e.book_id IS NOT NULL) AS has_explain
        FROM dim_book AS b
        LEFT JOIN dim_author AS a ON a.author_id = b.author_id
        LEFT JOIN mart_book_trend AS m
          ON m.book_id = b.book_id AND m.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        LEFT JOIN mart_book_opinion AS o
          ON o.book_id = b.book_id AND o.run_id = (SELECT MAX(run_id) FROM mart_book_opinion)
        LEFT JOIN mart_book_explain AS e
          ON e.book_id = b.book_id AND e.run_id = (SELECT MAX(run_id) FROM mart_book_explain)
        WHERE b.discovery_source = 'nobel'
          AND COALESCE(b.quality_status, 'ok') = 'ok'
        ORDER BY COALESCE(m.z_score_30, -100) DESC, b.title
        """,
    )
    laureates = _laureates_by_author()
    items: list[dict[str, Any]] = []
    for row in rows:
        author = clean_label(row.get("author_name"))
        year = _opt_int(row.get("first_published_year"))
        complete = bool(author) and year is not None
        if not complete and not include_incomplete:
            continue
        opinions = _opinion_json_fields(row) if row.get("reviews_total") is not None else None
        author_id = str(row.get("author_id") or "")
        laureate = laureates.get(author_id) or laureates.get(author_id.replace("wd:", ""))
        items.append(
            {
                "book_id": str(row["book_id"]),
                "title": str(row["title"]),
                "author": author,
                "first_published_year": year,
                "data_status": "complete" if complete else "incomplete",
                "award_year": laureate.get("year") if laureate else None,
                "award_motivation": laureate.get("motivation") if laureate else None,
                "stream": row.get("stream"),
                "z_score_30": _opt_float(row.get("z_score_30")),
                "accel_7_30": _opt_float(row.get("accel_7_30")),
                "views_30": _opt_int(row.get("views_30")),
                "wikipedia_url": normalize_url(row.get("wikipedia_url_ru"))
                or normalize_url(row.get("wikipedia_url_en")),
                "has_explain": bool(row.get("has_explain")),
                "opinion": opinions,
            }
        )
        if len(items) >= limit:
            break
    return items


def search_books(
    db: OlapDatabase,
    query: str,
    limit: int,
    include_service: bool = False,
    sort: str = "rank",
) -> list[dict[str, Any]]:
    pattern = f"%{query.strip().lower()}%"
    quality_filter = "" if include_service else "AND COALESCE(b.quality_status, 'ok') = 'ok'"
    candidate_limit = max(limit, limit * 5) if sort == "relevance" else limit
    rows = db.query(
        f"""
        SELECT b.book_id, b.title, b.original_title, b.original_language,
               b.first_published_year, b.quality_status, b.discovery_source,
               b.has_ru_translation, a.name AS author_name,
               m.z_score_30, m.accel_7_30, m.views_30,
               o.reviews_total, o.positive_share, o.neutral_share, o.negative_share,
               o.theme_summary, o.sentiment_source, o.coverage_note, o.sources_json,
               (e.book_id IS NOT NULL) AS has_explain
        FROM dim_book AS b
        LEFT JOIN dim_author AS a ON a.author_id = b.author_id
        LEFT JOIN mart_book_trend AS m
          ON m.book_id = b.book_id AND m.run_id = (SELECT MAX(run_id) FROM mart_book_trend)
        LEFT JOIN mart_book_opinion AS o
          ON o.book_id = b.book_id AND o.run_id = (SELECT MAX(run_id) FROM mart_book_opinion)
        LEFT JOIN mart_book_explain AS e
          ON e.book_id = b.book_id AND e.run_id = (SELECT MAX(run_id) FROM mart_book_explain)
        WHERE (LOWER(b.title) LIKE ? OR LOWER(COALESCE(b.original_title, '')) LIKE ?)
          {quality_filter}
        ORDER BY b.title
        LIMIT ?
        """,
        [pattern, pattern, candidate_limit],
    )
    items: list[dict[str, Any]] = []
    for row in rows:
        origin = classify_origin(
            row.get("original_language"),
            bool(row.get("has_ru_translation")),
            row.get("discovery_source"),
        )
        opinion = _opinion_json_fields(row) if row.get("reviews_total") is not None else None
        item = {
            "book_id": str(row["book_id"]),
            "title": str(row["title"]),
            "original_title": row.get("original_title"),
            "author": clean_label(row.get("author_name")),
            "language": row.get("original_language"),
            "first_published_year": _opt_int(row.get("first_published_year")),
            "quality_status": row.get("quality_status") or "ok",
            "origin": origin,
            "origin_label": origin_label(origin),
            "z_score_30": _opt_float(row.get("z_score_30")),
            "accel_7_30": _opt_float(row.get("accel_7_30")),
            "views_30": _opt_int(row.get("views_30")),
            "has_explain": bool(row.get("has_explain")),
            "opinion": opinion,
            "discovery_source": row.get("discovery_source"),
        }
        items.append(relevance.attach_search_relevance(item, query))
    if sort == "relevance":
        items = relevance.sort_by_search_relevance(items)
    return items[:limit]


def load_card(db: OlapDatabase, book_id: str) -> dict[str, Any] | None:
    rows = db.query(
        """
        SELECT run_id, as_of, book_id, stream, title_snapshot, trigger_count,
               card_json, sources_json, contrast_json, claims_total, claims_verified,
               coverage_note, llm_used
        FROM mart_book_explain
        WHERE run_id = (SELECT MAX(run_id) FROM mart_book_explain) AND book_id = ?
        """,
        [book_id],
    )
    if not rows:
        return None
    row = rows[0]
    return {
        "run_id": str(row["run_id"]),
        "book_id": str(row["book_id"]),
        "title": str(row["title_snapshot"]),
        "as_of": _opt_int(row.get("as_of")),
        "stream": row.get("stream"),
        "trigger_count": int(row.get("trigger_count") or 0),
        "claims_total": int(row.get("claims_total") or 0),
        "claims_verified": int(row.get("claims_verified") or 0),
        "llm_used": bool(row.get("llm_used")),
        "coverage_note": row.get("coverage_note"),
        "card": _sanitize_card(_loads_dict(row.get("card_json"))),
        "sources": _safe_sources(_loads_list(row.get("sources_json"))),
        "contrast": _loads_dict(row.get("contrast_json")),
    }


def _sanitize_card(card: dict[str, Any]) -> dict[str, Any]:
    """Проверяет ссылки и подписи внутри секций карточки «Почему»."""
    if not card:
        return card
    result = dict(card)
    sections: list[Any] = []
    for section in card.get("sections") or []:
        if not isinstance(section, dict):
            continue
        cleaned_section = dict(section)
        claims: list[Any] = []
        for claim in section.get("claims") or []:
            if not isinstance(claim, dict):
                continue
            cleaned_claim = dict(claim)
            evidence: list[Any] = []
            for item in claim.get("evidence") or []:
                if not isinstance(item, dict):
                    continue
                cleaned_item = dict(item)
                url = normalize_url(item.get("source_url"))
                cleaned_item["source_url"] = url
                name = clean_label(item.get("source_name"), url)
                cleaned_item["source_name"] = name
                if url or name or item.get("source_kind"):
                    evidence.append(cleaned_item)
            cleaned_claim["evidence"] = evidence
            claims.append(cleaned_claim)
        cleaned_section["claims"] = claims
        sections.append(cleaned_section)
    result["sections"] = sections
    return result


def _safe_sources(sources: list[Any]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for source in sources:
        if not isinstance(source, dict):
            continue
        url = normalize_url(source.get("url"))
        if not url:
            continue
        item = dict(source)
        item["url"] = url
        item["name"] = clean_label(source.get("name"), url) or url
        cleaned.append(item)
    return cleaned


def _split_ids(value: object) -> list[str]:
    if value is None:
        return []
    return [item for item in str(value).split(",") if item]


def _opt_int(value: object) -> int | None:
    return int(value) if value is not None else None


def _opt_float(value: object) -> float | None:
    return float(value) if value is not None else None


def _loads_dict(value: object) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(str(value))
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _loads_list(value: object) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    try:
        parsed = json.loads(str(value))
    except (json.JSONDecodeError, TypeError):
        return []
    return parsed if isinstance(parsed, list) else []
