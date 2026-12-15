"""Сборка снимка «Звезды» из открытых источников (Этап 1)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.collectors.base import HttpClient  # noqa: E402
from src.collectors.http_cache import HttpCache  # noqa: E402
from src.config import (  # noqa: E402
    DEMO_DB_PATH,
    MAX_SNAPSHOT_BOOKS,
    MIN_SNAPSHOT_BOOKS,
    OLAP_DB_PATH,
    PAGEVIEWS_DAYS,
    PAGEVIEWS_PROJECTS,
    SITELINK_LANGUAGES,
    SITELINK_LIMIT,
    SNAPSHOT_MANIFEST_PATH,
    ensure_directories,
)
from src.olap.db import OlapDatabase  # noqa: E402
from src.olap.snapshot import SnapshotError, SnapshotParams, build_snapshot  # noqa: E402

LOGGER = logging.getLogger("scripts.build_snapshot")

SNAPSHOT_CACHE_TTL_HOURS = 24 * 7


def parse_projects(value: str) -> tuple[str, ...]:
    projects: list[str] = []
    for item in value.split(","):
        key = item.strip()
        if not key:
            continue
        projects.append(PAGEVIEWS_PROJECTS.get(key, key))
    return tuple(projects)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Сборка OLAP-снимка «ЛитТренд»")
    parser.add_argument("--days", type=int, default=PAGEVIEWS_DAYS, help="Глубина истории")
    parser.add_argument(
        "--min-books", type=int, default=MIN_SNAPSHOT_BOOKS, help="Минимум книг с рядом"
    )
    parser.add_argument(
        "--max-books", type=int, default=MAX_SNAPSHOT_BOOKS, help="Максимум книг в снимке"
    )
    parser.add_argument("--top-days", type=int, default=1, help="Дней топов Wikimedia")
    parser.add_argument("--published-after", default="2015-01-01")
    parser.add_argument(
        "--sitelink-languages",
        default=",".join(SITELINK_LANGUAGES),
        help="Языки Википедий для обнаружения книг с sitelinks",
    )
    parser.add_argument("--sitelink-limit", type=int, default=SITELINK_LIMIT)
    parser.add_argument(
        "--projects",
        default="ru,en,ja,es,fr,de",
        help="Проекты Wikimedia через запятую или полные домены",
    )
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--offline", action="store_true", help="Только из SQLite-кэша")
    parser.add_argument("--db", type=Path, default=OLAP_DB_PATH)
    parser.add_argument("--output", type=Path, default=DEMO_DB_PATH)
    parser.add_argument("--manifest", type=Path, default=SNAPSHOT_MANIFEST_PATH)
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument(
        "--keep-db",
        action="store_true",
        help="Не удалять существующую базу перед сборкой",
    )
    parser.add_argument("--cache", type=Path, default=None, help="Путь к SQLite-кэшу")
    parser.add_argument("--log-level", default="INFO")
    return parser


async def run(args: argparse.Namespace) -> dict[str, object]:
    ensure_directories()
    params = SnapshotParams(
        days=args.days,
        min_books=args.min_books,
        max_books=args.max_books,
        top_days=args.top_days,
        published_after=args.published_after,
        projects=parse_projects(args.projects),
        concurrency=args.concurrency,
        sitelink_languages=tuple(
            item.strip() for item in args.sitelink_languages.split(",") if item.strip()
        ),
        sitelink_limit=args.sitelink_limit,
    )

    db_path: Path = args.db
    if db_path != Path(":memory:") and db_path.exists() and not args.keep_db:
        LOGGER.info("Удаляю предыдущую базу: %s", db_path)
        db_path.unlink()

    cache = HttpCache(args.cache) if args.cache else HttpCache()
    client = HttpClient(
        cache=cache,
        ttl_hours=SNAPSHOT_CACHE_TTL_HOURS,
        offline=args.offline,
    )

    db = OlapDatabase(db_path)
    try:
        async with client:
            manifest = await build_snapshot(
                client,
                db,
                params,
                export_path=None if args.no_export else args.output,
                manifest_path=args.manifest,
            )
    finally:
        db.close()
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        manifest = asyncio.run(run(args))
    except SnapshotError as error:
        LOGGER.error("Снимок не собран: %s", error)
        return 2
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
