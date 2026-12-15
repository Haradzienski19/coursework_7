"""Запуск анализа мнений читателей на собранном снимке (Этап 3)."""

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
    CACHE_DB_PATH,
    DEMO_DB_PATH,
    OPINION_MAX_BOOKS,
    OPINION_MIN_REVIEWS,
    OPINION_N_TOPICS,
    OPINION_REVIEWS_PER_SOURCE,
    OPINION_SOURCES,
)
from src.nlp.service import run_opinions  # noqa: E402
from src.olap.db import OlapDatabase  # noqa: E402

LOGGER = logging.getLogger("scripts.analyze_opinions")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Мнения читателей «ЛитТренд» (Этап 3)")
    parser.add_argument("--db", type=Path, default=DEMO_DB_PATH)
    parser.add_argument(
        "--sources",
        default=",".join(OPINION_SOURCES),
        help="Источники отзывов через запятую: fantlab,labirint,goodreads",
    )
    parser.add_argument(
        "--limit", type=int, default=OPINION_MAX_BOOKS, help="Сколько книг обработать"
    )
    parser.add_argument(
        "--max-reviews",
        type=int,
        default=OPINION_REVIEWS_PER_SOURCE,
        help="Максимум отзывов на источник для одной книги",
    )
    parser.add_argument("--min-reviews", type=int, default=OPINION_MIN_REVIEWS)
    parser.add_argument("--n-topics", type=int, default=OPINION_N_TOPICS)
    parser.add_argument("--as-of", default=None, help="Дата агрегации (YYYY-MM-DD)")
    parser.add_argument("--report", type=Path, default=None, help="Куда сохранить отчёт JSON")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Не записывать витрины review_raw/mart_book_opinion",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Не обращаться к сети, использовать только кэш",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


def _parse_sources(raw: str) -> list[str]:
    return [name.strip().lower() for name in raw.split(",") if name.strip()]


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

    sources = _parse_sources(args.sources)
    db = OlapDatabase(args.db, read_only=args.no_write)
    cache = HttpCache(CACHE_DB_PATH)
    client = HttpClient(cache=cache, offline=args.offline)

    async def _run():
        async with client:
            return await run_opinions(
                db,
                client,
                sources=sources,
                limit=args.limit,
                max_reviews=args.max_reviews,
                min_reviews=args.min_reviews,
                n_topics=args.n_topics,
                as_of=args.as_of,
                write_marts=not args.no_write,
            )

    try:
        if not args.no_write:
            db.initialize()
        report = asyncio.run(_run())
    finally:
        db.close()

    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        LOGGER.info("Отчёт сохранён: %s", args.report)

    print(json.dumps(report.to_dict(top=args.limit), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
