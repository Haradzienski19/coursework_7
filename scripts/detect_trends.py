"""Запуск детектора трендов на собранном снимке (Этап 2)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import DEMO_DB_PATH  # noqa: E402
from src.olap.db import OlapDatabase  # noqa: E402
from src.trends.config import DEFAULT_THRESHOLDS, TrendThresholds  # noqa: E402
from src.trends.service import detect_trends  # noqa: E402

LOGGER = logging.getLogger("scripts.detect_trends")


def load_thresholds(path: Path | None) -> TrendThresholds:
    """Читает пороги из JSON-файла калибровки или возвращает значения по умолчанию."""
    if path is None:
        return DEFAULT_THRESHOLDS
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("thresholds", payload) if isinstance(payload, dict) else {}
    return TrendThresholds.from_dict(values)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Детектор трендов «ЛитТренд»")
    parser.add_argument("--db", type=Path, default=DEMO_DB_PATH)
    parser.add_argument("--as-of", default=None, help="Дата детекции (YYYY-MM-DD)")
    parser.add_argument("--top", type=int, default=20, help="Сколько книг и направлений вывести")
    parser.add_argument("--thresholds", type=Path, default=None, help="JSON с порогами")
    parser.add_argument("--report", type=Path, default=None, help="Куда сохранить отчёт JSON")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Не записывать витрины mart_book_trend/mart_direction_trend",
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

    thresholds = load_thresholds(args.thresholds)
    db = OlapDatabase(args.db, read_only=args.no_write)
    try:
        if not args.no_write:
            db.initialize()
        report = detect_trends(
            db,
            thresholds=thresholds,
            as_of=args.as_of,
            write_marts=not args.no_write,
        )
    finally:
        db.close()

    payload = report.to_dict(top=args.top)
    if args.report is not None:
        target = args.report
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        LOGGER.info("Отчёт сохранён: %s", target)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
