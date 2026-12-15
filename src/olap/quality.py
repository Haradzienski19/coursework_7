"""Контентный фильтр: отделяет литературные книги от служебных записей."""

from __future__ import annotations

from dataclasses import dataclass

from src.collectors.models import BookMetadata

QUALITY_OK = "ok"
QUALITY_SERVICE = "service"
QUALITY_NON_LITERARY = "non_literary"

# Явные маркеры нелитературных изданий. Список намеренно узкий: задача —
# убрать кулинарные книги, инструкции и справочники, а не всю non-fiction.
NON_LITERARY_MARKERS: tuple[str, ...] = (
    "cookbook",
    "cook book",
    "recipe book",
    "recipe collection",
    "поваренная книга",
    "книга рецептов",
    "кулинарная книга",
    "кулинарные рецепты",
    "сборник рецептов",
    "manual",
    "user guide",
    "инструкция по эксплуатации",
    "руководство пользователя",
    "справочник",
    "самоучитель",
    "how-to book",
    "how to book",
    "diy manual",
)

NON_LITERARY_GENRES: tuple[str, ...] = (
    "cookbook",
    "кулинар",
    "рецепт",
    "manual",
    "справочник",
    "самоучитель",
    "руководство",
)

# Редакционный список подтверждённых нелитературных кейсов. Нужен, чтобы
# фильтр не зависел только от эвристик и был проверяем на защите.
EXPLICIT_NON_LITERARY_IDS: frozenset[str] = frozenset({"wd:Q486292"})


@dataclass(frozen=True, slots=True)
class QualityVerdict:
    status: str
    reason: str | None = None

    @property
    def is_published(self) -> bool:
        return self.status == QUALITY_OK


def _matches_marker(text: str, markers: tuple[str, ...]) -> str | None:
    lowered = text.lower()
    for marker in markers:
        if marker in lowered:
            return marker
    return None


def assess_book(
    *,
    book_id: str | None = None,
    title: str | None,
    genres: tuple[str, ...] = (),
    discovery_source: str | None = None,
) -> QualityVerdict:
    """Возвращает статус качества для книги.

    ``service`` — запись без нормального названия (QID, пустая строка).
    ``non_literary`` — кулинарная книга, инструкция или справочник.
    """
    normalized_title = (title or "").strip()
    if book_id and book_id in EXPLICIT_NON_LITERARY_IDS:
        return QualityVerdict(QUALITY_NON_LITERARY, "редакционный список нелитературных изданий")
    if not normalized_title or (
        normalized_title.upper().startswith("Q") and normalized_title[1:].isdigit()
    ):
        return QualityVerdict(QUALITY_SERVICE, "нет человекочитаемого названия")

    title_marker = _matches_marker(normalized_title, NON_LITERARY_MARKERS)
    if title_marker:
        return QualityVerdict(QUALITY_NON_LITERARY, f"маркер названия: {title_marker}")

    for genre in genres:
        genre_marker = _matches_marker(genre, NON_LITERARY_GENRES)
        if genre_marker:
            return QualityVerdict(QUALITY_NON_LITERARY, f"жанр: {genre}")

    if discovery_source == "service":
        return QualityVerdict(QUALITY_SERVICE, "служебный источник")
    return QualityVerdict(QUALITY_OK)


def assess_metadata(book: BookMetadata) -> QualityVerdict:
    return assess_book(
        book_id=book.book_id,
        title=book.title,
        genres=book.genres,
        discovery_source=book.discovery_source,
    )


def is_published_book(*, title: str | None, genres: tuple[str, ...] = ()) -> bool:
    return assess_book(title=title, genres=genres).is_published
