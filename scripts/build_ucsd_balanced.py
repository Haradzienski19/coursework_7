"""Сборка сбалансированного по рейтингам датасета UCSD Goodreads."""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger("scripts.build_ucsd_balanced")

RATINGS = (1, 2, 3, 4, 5)


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    with _open_text(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def group_by_rating(
    input_path: Path,
    min_text_len: int,
) -> dict[int, list[dict[str, Any]]]:
    by_rating: dict[int, list[dict[str, Any]]] = defaultdict(list)
    scanned = 0
    for record in iter_records(input_path):
        scanned += 1
        rating = record.get("rating")
        text = record.get("review_text") or record.get("text") or ""
        if not isinstance(rating, int) or rating not in RATINGS:
            continue
        if len(text.strip()) < min_text_len:
            continue
        by_rating[rating].append(record)
    LOGGER.info(
        "Прочитано %s строк, распределение: %s",
        scanned,
        {rating: len(by_rating.get(rating, [])) for rating in RATINGS},
    )
    return by_rating


def build_balanced(
    input_path: Path,
    output_path: Path,
    per_rating: int = 2500,
    min_text_len: int = 50,
    seed: int = 42,
) -> int:
    """Пишет JSONL.GZ с равным числом отзывов на каждый рейтинг 1..5."""
    by_rating = group_by_rating(input_path, min_text_len)
    available = {rating: len(by_rating.get(rating, [])) for rating in RATINGS}
    missing = [rating for rating, count in available.items() if count == 0]
    if missing:
        raise SystemExit(f"В исходном датасете нет отзывов для рейтингов: {missing}")

    sample_size = min(per_rating, min(available.values()))
    if sample_size < per_rating:
        LOGGER.warning(
            "Доступно только %s отзывов на рейтинг, размер выборки уменьшен",
            sample_size,
        )

    rng = random.Random(seed)
    balanced: list[dict[str, Any]] = []
    for rating in RATINGS:
        balanced.extend(rng.sample(by_rating[rating], sample_size))
    rng.shuffle(balanced)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as handle:
        for record in balanced:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    LOGGER.info(
        "Сохранено %s отзывов в %s (по %s на рейтинг)",
        len(balanced),
        output_path,
        sample_size,
    )
    return len(balanced)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Сбалансированный датасет Goodreads")
    parser.add_argument("--input", type=Path, required=True, help="Исходный JSONL/JSONL.GZ")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/goodreads_balanced.jsonl.gz"),
        help="Куда сохранить результат",
    )
    parser.add_argument("--per-rating", type=int, default=2500, help="Отзывов на каждый рейтинг")
    parser.add_argument("--min-text-len", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    build_balanced(
        input_path=args.input,
        output_path=args.output,
        per_rating=args.per_rating,
        min_text_len=args.min_text_len,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
