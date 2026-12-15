"""Запуск воспроизводимого экспериментального стенда «ЛитТренд».

Примеры:
    python scripts/run_experiment.py
    python scripts/run_experiment.py --sizes small,medium --contours all,ru
    python scripts/run_experiment.py --search-conditions baseline,relevance
    python scripts/run_experiment.py --db data/littrend_demo.duckdb --output data/results
    python scripts/run_experiment.py --live --live-titles "Война и мир,Мастер и Маргарита"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import DEMO_DB_PATH  # noqa: E402
from src.evaluation.harness import (  # noqa: E402
    DEFAULT_CONTOURS,
    DEFAULT_SEARCH_CONDITIONS,
    DEFAULT_SIZES,
    run_experiment,
    run_live_probe,
    write_reports,
)
from src.utils.paths import display_path  # noqa: E402


def _parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Экспериментальный стенд «ЛитТренд»")
    parser.add_argument("--db", type=Path, default=DEMO_DB_PATH)
    parser.add_argument("--output", type=Path, default=_PROJECT_ROOT / "data" / "results")
    parser.add_argument("--sizes", default=",".join(DEFAULT_SIZES))
    parser.add_argument("--contours", default=",".join(DEFAULT_CONTOURS))
    parser.add_argument("--search-conditions", default=",".join(DEFAULT_SEARCH_CONDITIONS))
    parser.add_argument("--queries-limit", type=int, default=30)
    parser.add_argument(
        "--live",
        action="store_true",
        help="Дополнительно прогнать живой поиск по сети (кэш/офлайн vs живой запрос)",
    )
    parser.add_argument("--live-titles", default="")
    parser.add_argument("--live-max-reviews", type=int, default=5)
    args = parser.parse_args(argv)

    if not args.db.exists():
        print(f"Снимок не найден: {display_path(args.db)}", file=sys.stderr)
        return 2

    report = run_experiment(
        args.db,
        sizes=_parse_csv(args.sizes),
        contours=_parse_csv(args.contours),
        queries_limit=args.queries_limit,
        search_conditions=_parse_csv(args.search_conditions),
    )

    if args.live:
        titles = _parse_csv(args.live_titles) or ["Война и мир"]
        report["live"] = asyncio.run(run_live_probe(titles, max_reviews=args.live_max_reviews))

    paths = write_reports(report, args.output)
    print(
        json.dumps(
            {
                "scenarios": len(report["scenarios"]),
                "search_conditions": len(report.get("search_conditions", [])),
                "summary": report["summary"],
                "reports": {name: display_path(path) for name, path in paths.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
