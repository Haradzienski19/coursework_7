"""Загрузка сбалансированного датасета UCSD Goodreads."""

from __future__ import annotations

import gzip
import json
import logging
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.nlp.text_clean import clean_text, cyrillic_share, latin_share

LOGGER = logging.getLogger(__name__)

LANGUAGE_MIN_SHARE = 0.55


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    """Отзыв с идентификаторами для группового разбиения."""

    review_id: str | None
    book_id: str | None
    user_id: str | None
    rating: int
    text: str


@dataclass
class LoadStats:
    scanned: int = 0
    kept: int = 0
    skipped_rating: int = 0
    skipped_short: int = 0
    skipped_language: int = 0
    skipped_invalid: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "scanned": self.scanned,
            "kept": self.kept,
            "skipped_rating": self.skipped_rating,
            "skipped_short": self.skipped_short,
            "skipped_language": self.skipped_language,
            "skipped_invalid": self.skipped_invalid,
        }


def _open_dataset(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def iter_raw_records(path: Path) -> Iterator[dict[str, Any]]:
    """Построчно читает JSONL/JSONL.GZ, пропуская повреждённые строки."""
    with _open_dataset(path) as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _matches_language(text: str, language: str) -> bool:
    if language == "any":
        return True
    if language == "en":
        return latin_share(text) >= LANGUAGE_MIN_SHARE
    if language == "ru":
        return cyrillic_share(text) >= LANGUAGE_MIN_SHARE
    raise ValueError(f"Неизвестный язык фильтра: {language!r}")


def _build_record(
    payload: dict[str, Any],
    min_text_len: int,
    language: str,
) -> tuple[ReviewRecord | None, str | None]:
    rating = payload.get("rating")
    if not isinstance(rating, (int, float)) or int(rating) not in (1, 2, 3, 4, 5):
        return None, "rating"

    raw_text = payload.get("review_text") or payload.get("text") or ""
    text = clean_text(raw_text)
    if len(text) < min_text_len:
        return None, "short"
    if not _matches_language(text, language):
        return None, "language"

    return (
        ReviewRecord(
            review_id=payload.get("review_id"),
            book_id=payload.get("book_id"),
            user_id=payload.get("user_id"),
            rating=int(rating),
            text=text,
        ),
        None,
    )


def load_goodreads_dataset(
    path: str | Path,
    limit: int = 0,
    min_text_len: int = 50,
    language: str = "en",
    seed: int = 42,
) -> tuple[list[ReviewRecord], LoadStats]:
    """Загружает отзывы с равномерной случайной подвыборкой при ``limit > 0``.

    Подвыборка выполняется резервуарным методом, чтобы не брать первые
    строки файла (они могут быть сгруппированы по книге или пользователю).
    """
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Датасет не найден: {dataset_path}")

    stats = LoadStats()
    rng = random.Random(seed)
    reservoir: list[ReviewRecord] = []
    accepted = 0

    for payload in iter_raw_records(dataset_path):
        stats.scanned += 1
        record, reason = _build_record(payload, min_text_len, language)
        if record is None:
            if reason == "rating":
                stats.skipped_rating += 1
            elif reason == "short":
                stats.skipped_short += 1
            elif reason == "language":
                stats.skipped_language += 1
            else:
                stats.skipped_invalid += 1
            continue

        accepted += 1
        if limit <= 0 or len(reservoir) < limit:
            reservoir.append(record)
        else:
            position = rng.randrange(accepted)
            if position < limit:
                reservoir[position] = record

    stats.kept = len(reservoir)
    LOGGER.info("Загрузка датасета %s: %s", dataset_path, stats.as_dict())
    return reservoir, stats


def group_ids(records: list[ReviewRecord], key: str = "book_id") -> list[str]:
    """Возвращает список групповых ключей для разбиения."""
    if key not in {"book_id", "user_id"}:
        raise ValueError(f"Неподдерживаемый групповой ключ: {key!r}")
    groups: list[str] = []
    for record in records:
        value = getattr(record, key)
        groups.append(str(value) if value is not None else "missing")
    return groups
