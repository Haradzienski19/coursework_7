"""Пересборка витрины кластеров для существующего снимка."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import CLUSTER_MAX_CLUSTERS, DEMO_DB_PATH  # noqa: E402
from src.olap.db import OlapDatabase  # noqa: E402
from src.trends.clusters import build_clusters  # noqa: E402
from src.utils.paths import display_path  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Построение кластеров книг")
    parser.add_argument("--db", type=Path, default=DEMO_DB_PATH)
    parser.add_argument("--max-clusters", type=int, default=CLUSTER_MAX_CLUSTERS)
    args = parser.parse_args(argv)
    db = OlapDatabase(args.db)
    try:
        db.initialize()
        report = build_clusters(db, max_clusters=args.max_clusters)
    finally:
        db.close()
    print(json.dumps({"db": display_path(args.db), **report.to_dict()}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
