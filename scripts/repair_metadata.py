"""Ремонт метаданных существующего снимка без полной пересборки.

Исправляет служебные подписи (genid), небезопасные ссылки и выставляет
контентный статус книг. Запускается вручную после обновления схемы.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import DEMO_DB_PATH, OLAP_DB_PATH, SNAPSHOT_MANIFEST_PATH  # noqa: E402
from src.olap.db import OlapDatabase  # noqa: E402
from src.olap.quality import assess_book  # noqa: E402
from src.utils.paths import display_path  # noqa: E402
from src.utils.urls import clean_label, clean_text_mentions, normalize_url  # noqa: E402


def repair_authors(db: OlapDatabase) -> int:
    changed = 0
    for row in db.query("SELECT author_id, name FROM dim_author"):
        name = clean_label(row["name"], "автор не указан") or "автор не указан"
        if name != row["name"]:
            db.execute(
                "UPDATE dim_author SET name = ? WHERE author_id = ?", [name, row["author_id"]]
            )
            changed += 1
    return changed


def repair_books(db: OlapDatabase) -> int:
    changed = 0
    genres_by_book: dict[str, tuple[str, ...]] = {}
    for row in db.query(
        """
        SELECT bd.book_id, d.genre
        FROM bridge_book_direction AS bd
        JOIN dim_direction AS d ON d.direction_id = bd.direction_id
        """
    ):
        genres_by_book.setdefault(str(row["book_id"]), ())
        genres_by_book[str(row["book_id"])] += (str(row["genre"]),) if row["genre"] else ()
    for row in db.query(
        "SELECT book_id, title, discovery_source, wikipedia_url_ru, wikipedia_url_en FROM dim_book"
    ):
        verdict = assess_book(
            book_id=str(row["book_id"]),
            title=row["title"],
            genres=genres_by_book.get(str(row["book_id"]), ()),
            discovery_source=row["discovery_source"],
        )
        url_ru = normalize_url(row["wikipedia_url_ru"])
        url_en = normalize_url(row["wikipedia_url_en"])
        if (
            verdict.status != "ok"
            or url_ru != row["wikipedia_url_ru"]
            or url_en != row["wikipedia_url_en"]
        ):
            db.execute(
                """
                UPDATE dim_book
                SET quality_status = ?, quality_reason = ?, wikipedia_url_ru = ?, wikipedia_url_en = ?
                WHERE book_id = ?
                """,
                [verdict.status, verdict.reason, url_ru, url_en, row["book_id"]],
            )
            changed += 1
    return changed


def repair_text_artifacts(db: OlapDatabase) -> int:
    changed = 0
    for row in db.query("SELECT run_id, fact_id, statement FROM explain_fact"):
        cleaned = clean_text_mentions(str(row["statement"]))
        if cleaned != row["statement"]:
            db.execute(
                "UPDATE explain_fact SET statement = ? WHERE run_id = ? AND fact_id = ?",
                [cleaned, row["run_id"], row["fact_id"]],
            )
            changed += 1
    for row in db.query("SELECT run_id, book_id, card_json, sources_json FROM mart_book_explain"):
        card = clean_text_mentions(str(row["card_json"] or ""))
        sources = clean_text_mentions(str(row["sources_json"] or ""))
        if card != (row["card_json"] or "") or sources != (row["sources_json"] or ""):
            db.execute(
                """
                UPDATE mart_book_explain
                SET card_json = ?, sources_json = ?
                WHERE run_id = ? AND book_id = ?
                """,
                [card, sources, row["run_id"], row["book_id"]],
            )
            changed += 1
    return changed


def repair_candidates(db: OlapDatabase) -> int:
    changed = 0
    for row in db.query("SELECT book_id, discovery_source, author_name FROM stg_candidate"):
        name = clean_label(row["author_name"])
        if name != row["author_name"]:
            db.execute(
                """
                UPDATE stg_candidate SET author_name = ?
                WHERE book_id = ? AND discovery_source = ?
                """,
                [name, row["book_id"], row["discovery_source"]],
            )
            changed += 1
    return changed


def repair_manifest(path: Path) -> None:
    if not path.exists():
        return
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return
    if isinstance(payload, dict) and payload.get("export_path"):
        payload["export_path"] = display_path(payload["export_path"])
        payload["export_path_relative"] = True
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def repair_database(path: Path) -> dict[str, int]:
    db = OlapDatabase(path)
    try:
        db.initialize()
        return {
            "authors": repair_authors(db),
            "books": repair_books(db),
            "artifacts": repair_text_artifacts(db),
            "candidates": repair_candidates(db),
        }
    finally:
        db.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ремонт метаданных снимка")
    parser.add_argument("--db", type=Path, nargs="*", default=[DEMO_DB_PATH, OLAP_DB_PATH])
    parser.add_argument("--manifest", type=Path, default=SNAPSHOT_MANIFEST_PATH)
    args = parser.parse_args(argv)
    for path in args.db:
        if not path.exists():
            print(f"Пропуск: {path} не найден")
            continue
        report = repair_database(path)
        print(json.dumps({"db": display_path(path), **report}, ensure_ascii=False))
    repair_manifest(args.manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
