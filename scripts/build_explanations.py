"""Запуск экспертного слоя «Почему» на собранном снимке (Этап 4)."""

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
from src.config import CACHE_DB_PATH, DEMO_DB_PATH, EXPERT_MAX_BOOKS, EXPERT_TOP_TERMS  # noqa: E402
from src.expert.config import ExpertSettings  # noqa: E402
from src.expert.llm import OllamaGenerator  # noqa: E402
from src.expert.service import run_explanations  # noqa: E402
from src.olap.db import OlapDatabase  # noqa: E402

LOGGER = logging.getLogger("scripts.build_explanations")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Экспертный слой «Почему» (Этап 4)")
    parser.add_argument("--db", type=Path, default=DEMO_DB_PATH)
    parser.add_argument("--limit", type=int, default=EXPERT_MAX_BOOKS)
    parser.add_argument("--top-terms", type=int, default=EXPERT_TOP_TERMS)
    parser.add_argument("--as-of", default=None, help="Дата карточки (YYYY-MM-DD)")
    parser.add_argument("--trend-run", default=None, help="run_id витрины трендов")
    parser.add_argument("--opinion-run", default=None, help="run_id витрины мнений")
    parser.add_argument("--direction-run", default=None, help="run_id витрины направлений")
    parser.add_argument("--report", type=Path, default=None, help="Куда сохранить отчёт JSON")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Не записывать витрины explain_fact/mart_book_explain",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Не обращаться к сети, использовать только кэш",
    )
    parser.add_argument(
        "--enrich",
        action="store_true",
        help="Обогатить факты экранизациями из Wikidata (P144)",
    )
    parser.add_argument(
        "--llm",
        action="store_true",
        help="Разрешить локальную Ollama со строгой проверкой и fallback",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser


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

    settings = ExpertSettings(max_books=args.limit, top_terms=args.top_terms, use_llm=args.llm)
    db = OlapDatabase(args.db, read_only=args.no_write)
    cache = HttpCache(CACHE_DB_PATH)
    client = HttpClient(cache=cache, offline=args.offline)

    generator: OllamaGenerator | None = None
    if args.llm:
        candidate = OllamaGenerator(timeout_seconds=settings.llm_timeout_seconds)
        if candidate.available():
            generator = candidate
        else:
            LOGGER.warning("Ollama недоступна: карточки будут детерминированными")

    async def _run():
        async with client:
            return await run_explanations(
                db,
                client if args.enrich else None,
                as_of=args.as_of,
                limit=args.limit,
                trend_run_id=args.trend_run,
                opinion_run_id=args.opinion_run,
                direction_run_id=args.direction_run,
                enrich=args.enrich,
                generator=generator,
                settings=settings,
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
