"""Контрастные слова: log-odds с informative Dirichlet prior.

В снимке нет даты написания отзыва, поэтому временной контраст
«период тренда против базового фона» недоступен. Модуль считает два
проверяемых контраста: книга против корпуса остальных книг и похвала
против критики внутри книги.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from src.nlp.wordclouds import STOP_WORDS

TOKEN_RE = re.compile(r"[a-zа-яё]{3,}")
RAW_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё]{3,}")
CYRILLIC_RE = re.compile(r"[а-яё]")
LATIN_RE = re.compile(r"[a-z]")
DEFAULT_ALPHA = 0.01


def term_language(term: str) -> str:
    """Определяет язык термина: кириллица — русский, латиница — английский."""
    return "ru" if CYRILLIC_RE.search(term) else "en"


# Служебные метки витрин отзывов и артефакты разметки, которые не отражают
# читательское мнение.
PLATFORM_STOPWORDS: frozenset[str] = frozenset(
    {
        "товар",
        "куплен",
        "рецензий",
        "оценок",
        "рейтинг",
        "лабиринт",
        "labirint",
        "фантлаб",
        "fantlab",
        "goodreads",
        "пользователь",
        "комментарий",
        "quot",
        "nbsp",
        "amp",
        "lt",
        "gt",
        "http",
        "https",
        "www",
        "href",
        "span",
        "div",
        "img",
    }
)


def is_noise_term(term: str) -> bool:
    """Отсекает очевидный мусор: смешанные алфавиты, разметку и повторы символов.

    Термин может быть униграммой или биграммой; проверяется каждый компонент.
    """
    for part in term.split():
        if not part:
            return True
        if part in PLATFORM_STOPWORDS:
            return True
        compact = part
        has_cyrillic = bool(CYRILLIC_RE.search(compact))
        has_latin = bool(LATIN_RE.search(compact))
        if has_cyrillic and has_latin:
            return True
        if len(set(compact)) == 1:
            return True
    return False


def proper_name_tokens(
    texts: Sequence[str],
    *,
    min_capitalized: int = 2,
    ratio: float = 0.8,
) -> set[str]:
    """Токены, которые почти всегда пишутся с заглавной буквы: имена и топонимы.

    Эвристика нечёткая и работает только на отзывах: если слово встречается с
    заглавной буквы не менее ``min_capitalized`` раз и доля таких вхождений не
    ниже ``ratio``, оно считается собственным именем и не выносится в контраст.
    """
    capitalized: Counter[str] = Counter()
    lowercase: Counter[str] = Counter()
    for text in texts:
        for raw in RAW_TOKEN_RE.findall(text or ""):
            low = raw.lower()
            if raw[:1].isupper():
                capitalized[low] += 1
            else:
                lowercase[low] += 1
    names: set[str] = set()
    for term, count in capitalized.items():
        if count >= min_capitalized and count / (count + lowercase.get(term, 0)) >= ratio:
            names.add(term)
    return names


@dataclass(frozen=True, slots=True)
class ContrastTerm:
    """Термин и его статистика в целевом и фоновом корпусах."""

    term: str
    target_count: int
    background_count: int
    log_odds: float
    z_score: float

    @property
    def language(self) -> str:
        return term_language(self.term)

    def to_dict(self) -> dict[str, object]:
        return {
            "term": self.term,
            "language": self.language,
            "target_count": self.target_count,
            "background_count": self.background_count,
            "log_odds": round(self.log_odds, 4),
            "z_score": round(self.z_score, 4),
        }


@dataclass(frozen=True, slots=True)
class ContrastResult:
    """Результат двух контрастов по книге."""

    book_vs_background: tuple[ContrastTerm, ...]
    praise_terms: tuple[ContrastTerm, ...]
    criticism_terms: tuple[ContrastTerm, ...]
    background_reviews: int
    coverage_note: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "book_vs_background": [term.to_dict() for term in self.book_vs_background],
            "praise_terms": [term.to_dict() for term in self.praise_terms],
            "criticism_terms": [term.to_dict() for term in self.criticism_terms],
            "background_reviews": self.background_reviews,
            "coverage_note": self.coverage_note,
        }

    @property
    def is_empty(self) -> bool:
        return not (self.book_vs_background or self.praise_terms or self.criticism_terms)


def tokenize(text: str) -> list[str]:
    """Приводит текст к токенам из букв длиной не менее трёх."""
    return TOKEN_RE.findall((text or "").lower())


def term_counts(
    texts: Sequence[str],
    stopwords: Sequence[str] | frozenset[str] = STOP_WORDS,
    extra_stopwords: Sequence[str] = (),
) -> Counter[str]:
    """Считает униграммы и биграммы после фильтрации стоп-слов."""
    blocked = {word.lower() for word in stopwords} | {word.lower() for word in extra_stopwords}
    counts: Counter[str] = Counter()
    for text in texts:
        tokens = [token for token in tokenize(text) if token not in blocked]
        counts.update(tokens)
        counts.update(f"{left} {right}" for left, right in zip(tokens, tokens[1:], strict=False))
    return counts


def log_odds_terms(
    target: Counter[str],
    background: Counter[str],
    *,
    min_count: int = 2,
    top_n: int = 8,
    alpha: float = DEFAULT_ALPHA,
) -> tuple[ContrastTerm, ...]:
    """Возвращает термины, перепредставленные в целевом корпусе."""
    target_total = sum(target.values())
    background_total = sum(background.values())
    if target_total == 0 or background_total == 0:
        return ()

    vocabulary = set(target) | set(background)
    vocab_size = max(len(vocabulary), 1)
    target_denominator = target_total + alpha * vocab_size
    background_denominator = background_total + alpha * vocab_size

    terms: list[ContrastTerm] = []
    for term in vocabulary:
        target_count = target.get(term, 0)
        if target_count < min_count:
            continue
        if is_noise_term(term):
            continue
        background_count = background.get(term, 0)
        log_odds = math.log((target_count + alpha) / target_denominator) - math.log(
            (background_count + alpha) / background_denominator
        )
        variance = 1.0 / (target_count + alpha) + 1.0 / (background_count + alpha)
        z_score = log_odds / math.sqrt(variance)
        terms.append(
            ContrastTerm(
                term=term,
                target_count=target_count,
                background_count=background_count,
                log_odds=log_odds,
                z_score=z_score,
            )
        )

    terms.sort(key=lambda item: (-item.z_score, -item.target_count, item.term))
    return tuple(terms[:top_n])


def compare_reviews(
    book_texts: Sequence[str],
    background_texts: Sequence[str],
    positive_texts: Sequence[str],
    negative_texts: Sequence[str],
    *,
    extra_stopwords: Sequence[str] = (),
    top_n: int = 8,
    min_count: int = 2,
) -> ContrastResult:
    """Считает контрасты книги с фоном и похвалы с критикой."""
    notes: list[str] = []
    if not book_texts:
        return ContrastResult((), (), (), len(background_texts), "нет отзывов книги")
    if len(background_texts) < 2:
        notes.append("недостаточный фон для контраста")
    if min_count < 1:
        min_count = 1
    if len(book_texts) < 3:
        min_count = 1

    names = proper_name_tokens(book_texts)
    blocked_extra = tuple(
        dict.fromkeys((*extra_stopwords, *sorted(PLATFORM_STOPWORDS), *sorted(names)))
    )
    book_counts = term_counts(book_texts, extra_stopwords=blocked_extra)
    background_counts = term_counts(background_texts, extra_stopwords=blocked_extra)
    book_terms = log_odds_terms(
        book_counts,
        background_counts,
        min_count=min_count,
        top_n=top_n,
    )

    praise_terms: tuple[ContrastTerm, ...] = ()
    criticism_terms: tuple[ContrastTerm, ...] = ()
    if positive_texts and negative_texts:
        positive_counts = term_counts(positive_texts, extra_stopwords=blocked_extra)
        negative_counts = term_counts(negative_texts, extra_stopwords=blocked_extra)
        polarity_min_count = 1 if min(len(positive_texts), len(negative_texts)) < 3 else min_count
        praise_terms = log_odds_terms(
            positive_counts,
            negative_counts,
            min_count=polarity_min_count,
            top_n=top_n,
        )
        criticism_terms = log_odds_terms(
            negative_counts,
            positive_counts,
            min_count=polarity_min_count,
            top_n=top_n,
        )
    else:
        notes.append("нет одной из полярностей для контраста похвалы и критики")

    note = "; ".join(notes) if notes else None
    return ContrastResult(
        book_vs_background=book_terms,
        praise_terms=praise_terms,
        criticism_terms=criticism_terms,
        background_reviews=len(background_texts),
        coverage_note=note,
    )
