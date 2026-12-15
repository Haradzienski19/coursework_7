"""Сопоставление упоминаний книг в текстах RSS и списков."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from email.utils import parsedate_to_datetime

from src.collectors.models import FeedItem
from src.olap.transform import normalize_title

MIN_TITLE_LENGTH = 4


@dataclass(frozen=True, slots=True)
class MentionRecord:
    book_id: str
    date_id: int
    mentions: int
    origin: str


@dataclass(frozen=True, slots=True)
class MentionIndex:
    patterns: tuple[tuple[str, re.Pattern[str]], ...]

    @property
    def size(self) -> int:
        return len(self.patterns)

    def find(self, text: str) -> list[str]:
        normalized = normalize_title(text)
        return [book_id for book_id, pattern in self.patterns if pattern.search(normalized)]


def build_index(books: Iterable[tuple[str, str]]) -> MentionIndex:
    """Строит индекс «нормализованное название -> book_id»."""
    patterns: list[tuple[str, re.Pattern[str]]] = []
    seen: set[str] = set()
    for book_id, title in books:
        normalized = normalize_title(title)
        if len(normalized) < MIN_TITLE_LENGTH or normalized in seen:
            continue
        seen.add(normalized)
        patterns.append(
            (book_id, re.compile(rf"(?<!\w){re.escape(normalized)}(?!\w)", re.IGNORECASE))
        )
    return MentionIndex(patterns=tuple(patterns))


def parse_published(value: str | None, fallback: date | None = None) -> int:
    """Приводит дату публикации к ``YYYYMMDD``."""
    if value:
        try:
            parsed = parsedate_to_datetime(value)
            return parsed.year * 10000 + parsed.month * 100 + parsed.day
        except (TypeError, ValueError, IndexError):
            pass
        try:
            parsed_date = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return parsed_date.year * 10000 + parsed_date.month * 100 + parsed_date.day
        except ValueError:
            pass
    current = fallback or date.today()
    return current.year * 10000 + current.month * 100 + current.day


def extract_mentions(
    items: Sequence[FeedItem],
    index: MentionIndex,
    fallback_date: date | None = None,
) -> list[MentionRecord]:
    """Считает упоминания книг; одна запись на книгу, дату и источник."""
    counter: Counter[tuple[str, int, str]] = Counter()
    for item in items:
        text = f"{item.title} {item.summary}"
        date_id = parse_published(item.published, fallback_date)
        for book_id in set(index.find(text)):
            counter[(book_id, date_id, item.feed)] += 1
    return [
        MentionRecord(book_id=book_id, date_id=date_id, mentions=mentions, origin=origin)
        for (book_id, date_id, origin), mentions in sorted(counter.items())
    ]
