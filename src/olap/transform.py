"""Преобразование метаданных в измерения «Звезды»."""

from __future__ import annotations

import hashlib
import re
from datetime import date

POETRY_GENRES = (
    "поэзия",
    "poetry",
    "poem",
    "стихотворение",
    "верлибр",
    "хайку",
    "танка",
    "неохайку",
    "неотанку",
)

COUNTRY_TO_REGION: dict[str, str] = {
    "Россия": "Россия",
    "Russia": "Россия",
    "СССР": "Россия",
    "Soviet Union": "Россия",
    "Украина": "Восточная Европа",
    "Ukraine": "Восточная Европа",
    "Беларусь": "Восточная Европа",
    "Belarus": "Восточная Европа",
    "Польша": "Восточная Европа",
    "Poland": "Восточная Европа",
    "Чехия": "Восточная Европа",
    "Czech Republic": "Восточная Европа",
    "Германия": "Западная Европа",
    "Germany": "Западная Европа",
    "Франция": "Западная Европа",
    "France": "Западная Европа",
    "Великобритания": "Западная Европа",
    "United Kingdom": "Западная Европа",
    "Англия": "Западная Европа",
    "England": "Западная Европа",
    "Ирландия": "Западная Европа",
    "Ireland": "Западная Европа",
    "Испания": "Западная Европа",
    "Spain": "Западная Европа",
    "Италия": "Западная Европа",
    "Italy": "Западная Европа",
    "Португалия": "Западная Европа",
    "Portugal": "Западная Европа",
    "США": "Северная Америка",
    "United States of America": "Северная Америка",
    "United States": "Северная Америка",
    "Канада": "Северная Америка",
    "Canada": "Северная Америка",
    "Мексика": "Латинская Америка",
    "Mexico": "Латинская Америка",
    "Аргентина": "Латинская Америка",
    "Argentina": "Латинская Америка",
    "Бразилия": "Латинская Америка",
    "Brazil": "Латинская Америка",
    "Колумбия": "Латинская Америка",
    "Colombia": "Латинская Америка",
    "Чили": "Латинская Америка",
    "Chile": "Латинская Америка",
    "Перу": "Латинская Америка",
    "Peru": "Латинская Америка",
    "Япония": "Япония",
    "Japan": "Япония",
    "Китай": "Китай",
    "China": "Китай",
    "Корея": "Корея",
    "South Korea": "Корея",
    "Индия": "Южная Азия",
    "India": "Южная Азия",
    "Турция": "Ближний Восток",
    "Turkey": "Ближний Восток",
    "Иран": "Ближний Восток",
    "Iran": "Ближний Восток",
    "Израиль": "Ближний Восток",
    "Israel": "Ближний Восток",
    "Египет": "Африка",
    "Egypt": "Африка",
    "Нигерия": "Африка",
    "Nigeria": "Африка",
    "ЮАР": "Африка",
    "South Africa": "Африка",
    "Австралия": "Океания",
    "Australia": "Океания",
    "Новая Зеландия": "Океания",
    "New Zealand": "Океания",
}

UNKNOWN_REGION = "Не определено"


def normalize_title(title: str) -> str:
    """Нормализует название для сопоставления упоминаний."""
    cleaned = re.sub(r"[«»\"'`]", " ", (title or "").lower())
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def age_category(first_published_year: int | None, today: date | None = None) -> str:
    """Классифицирует книгу: новинка (<= 24 мес.), классика (> 25 лет), бэклист."""
    if first_published_year is None:
        return "unknown"
    current = today or date.today()
    age_years = current.year - first_published_year
    if age_years < 0:
        return "unknown"
    if age_years <= 2:
        return "new"
    if age_years > 25:
        return "classic"
    return "backlist"


def form_from_genres(genres: tuple[str, ...] | list[str]) -> str:
    """Определяет форму произведения по жанрам."""
    lowered = " ".join(genre.lower() for genre in genres)
    return "поэзия" if any(marker in lowered for marker in POETRY_GENRES) else "проза"


def macro_region(country: str | None) -> str:
    if not country:
        return UNKNOWN_REGION
    return COUNTRY_TO_REGION.get(country, country)


def direction_id(region: str, genre: str, form: str) -> str:
    """Детерминированный ключ направления."""
    raw = f"{region}|{genre}|{form}".lower()
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    return f"dir:{digest}"


def book_id_from_wikidata(qid: str) -> str:
    return f"wd:{qid}" if not qid.startswith("wd:") else qid


def book_id_from_openlibrary(work_key: str) -> str:
    cleaned = work_key.rsplit("/", 1)[-1]
    return f"ol:{cleaned}"


def wikipedia_url(project: str, title: str) -> str:
    return f"https://{project}/wiki/{title.replace(' ', '_')}"
