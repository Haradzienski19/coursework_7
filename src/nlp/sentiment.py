"""Классификатор тональности отзывов с ленивой загрузкой модели."""

from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from src.config import (
    SENTIMENT_BATCH_SIZE,
    SENTIMENT_DEVICE,
    SENTIMENT_MAX_CHARS,
    SENTIMENT_MODEL_DIR,
    SENTIMENT_MODEL_ID,
)
from src.nlp.labels import POLARITIES, normalize_sentiment_label
from src.nlp.text_clean import normalize_whitespace

LOGGER = logging.getLogger(__name__)

POSITIVE_STEMS: tuple[str, ...] = (
    "good",
    "great",
    "excellent",
    "amazing",
    "love",
    "loved",
    "beautiful",
    "brilliant",
    "masterpiece",
    "pleasant",
    "wonderful",
    "engaging",
    "powerful",
    "best",
    "favorite",
    "fantastic",
    "insightful",
    "хорош",
    "отличн",
    "прекрас",
    "супер",
    "понрав",
    "шедевр",
    "впечатля",
    "сильн",
    "увлека",
    "увлекательн",
    "замечательн",
    "классн",
    "душевн",
    "интерес",
    "потряса",
    "трогательн",
    "ярк",
    "захват",
    "чудесн",
    "восхит",
    "великолепн",
    "талантлив",
    "глубок",
    "динамичн",
    "необычн",
    "атмосферн",
    "рекоменд",
    "восторг",
    "достойн",
    "продуман",
    "оригинальн",
    "свеж",
    "интригу",
    "любим",
    "люблю",
)

NEGATIVE_STEMS: tuple[str, ...] = (
    "bad",
    "terrible",
    "boring",
    "worst",
    "hate",
    "awful",
    "weak",
    "messy",
    "slow",
    "disappointing",
    "poor",
    "flat",
    "predictable",
    "confusing",
    "dull",
    "annoying",
    "ridiculous",
    "overrated",
    "плох",
    "ужас",
    "скучн",
    "отврат",
    "разочаров",
    "слит",
    "затянут",
    "слаб",
    "неинтерес",
    "банальн",
    "плоск",
    "раздража",
    "смазан",
    "сумбурн",
    "примитивн",
    "нудн",
    "глуп",
    "нелеп",
    "пусто",
    "пусты",
    "пустая",
    "пустое",
    "пустым",
    "пустых",
    "тягомот",
    "занудн",
    "недостат",
    "минус",
    "провал",
    "блекл",
    "пресн",
    "однообраз",
    "поверхностн",
    "скомкан",
    "нелогичн",
    "абсурд",
    "ерунд",
    "бред",
    "халтур",
    "дешев",
    "картон",
    "нежив",
    "бездар",
    "убог",
    "тосклив",
    "надоед",
    "утом",
    "непродуман",
    "неубедительн",
    "натянут",
    "вторичн",
    "предсказуем",
    "пафосн",
    "слащав",
)

NEGATORS: frozenset[str] = frozenset({"не", "ни", "без", "not", "no", "never", "without", "cannot"})
NEGATION_WINDOW = 2

LOCAL_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zа-яё]+", (text or "").lower())


def _polarity(token: str) -> int:
    if any(token.startswith(stem) for stem in POSITIVE_STEMS):
        return 1
    if any(token.startswith(stem) for stem in NEGATIVE_STEMS):
        return -1
    return 0


def lexicon_score(text: str) -> tuple[int, int]:
    """Считает положительные и отрицательные срабатывания с учётом отрицаний."""
    tokens = _tokenize(text)
    positive = 0
    negative = 0
    for index, token in enumerate(tokens):
        polarity = _polarity(token)
        if polarity == 0:
            continue
        window = tokens[max(0, index - NEGATION_WINDOW) : index]
        if any(item in NEGATORS for item in window):
            polarity = -polarity
        if polarity > 0:
            positive += 1
        else:
            negative += 1
    return positive, negative


def has_local_weights(directory: Path) -> bool:
    """Проверяет, что в локальном каталоге модели есть файл весов."""
    return any((directory / name).exists() for name in LOCAL_WEIGHT_FILES)


class SentimentClassifier:
    """Батчевая классификация тональности с лексиконным fallback."""

    def __init__(
        self,
        model_id: str | None = None,
        model_dir: Path | None = None,
        device: int | None = None,
        batch_size: int | None = None,
        use_transformer: bool = True,
    ) -> None:
        self.model_id = model_id or SENTIMENT_MODEL_ID
        self.model_dir = (model_dir or SENTIMENT_MODEL_DIR).resolve()
        self.device = SENTIMENT_DEVICE if device is None else device
        self.batch_size = batch_size or SENTIMENT_BATCH_SIZE
        self.use_transformer = use_transformer
        self._pipeline = None
        self._pipeline_failed = False
        self.last_source = "transformer" if use_transformer else "lexicon"

    def _model_source(self) -> str | Path:
        if self.model_dir.exists() and has_local_weights(self.model_dir):
            return self.model_dir
        if self.model_dir.exists() and not has_local_weights(self.model_dir):
            LOGGER.warning(
                "В каталоге %s нет файлов весов, используется модель из Hub: %s",
                self.model_dir,
                self.model_id,
            )
        return self.model_id

    def _get_pipeline(self):
        if not self.use_transformer or self._pipeline_failed:
            return None
        if self._pipeline is not None:
            return self._pipeline
        try:
            from transformers import pipeline

            self._pipeline = pipeline(
                "sentiment-analysis",
                model=str(self._model_source()),
                device=self.device,
            )
            LOGGER.info("Модель тональности загружена: %s", self.model_id)
        except Exception as error:  # noqa: BLE001 - нужен fallback без падения пайплайна
            self._pipeline_failed = True
            LOGGER.warning(
                "Не удалось загрузить модель %s (%s), используется лексикон",
                self.model_id,
                error,
            )
        return self._pipeline

    @staticmethod
    def classify_with_lexicon(text: str) -> str:
        positive, negative = lexicon_score(text)
        if positive > negative:
            return "positive"
        if negative > positive:
            return "negative"
        return "neutral"

    def classify(self, texts: Sequence[str]) -> list[str]:
        """Классифицирует пакет текстов, возвращая negative/neutral/positive."""
        cleaned = [normalize_whitespace(text)[:SENTIMENT_MAX_CHARS] for text in texts]
        if not cleaned:
            return []

        model = self._get_pipeline()
        if model is None:
            self.last_source = "lexicon"
            return [self.classify_with_lexicon(text) for text in cleaned]

        try:
            raw_results = model(
                cleaned,
                truncation=True,
                batch_size=self.batch_size,
            )
        except Exception as error:  # noqa: BLE001 - деградация вместо падения
            LOGGER.warning("Ошибка инференса модели (%s), используется лексикон", error)
            self.last_source = "lexicon"
            return [self.classify_with_lexicon(text) for text in cleaned]

        self.last_source = "transformer"

        if isinstance(raw_results, dict):
            raw_results = [raw_results]
        return [
            normalize_sentiment_label(item.get("label", ""), item.get("score"))
            for item in raw_results
        ]


def polarity_counts(polarities: Sequence[str]) -> dict[str, int]:
    """Считает количество отзывов по каждой тональности."""
    counter = Counter(polarities)
    return {polarity: counter.get(polarity, 0) for polarity in POLARITIES}


def polarity_shares(counts: dict[str, int]) -> dict[str, int]:
    """Переводит счётчики в проценты, гарантируя сумму 100."""
    total = sum(counts.values())
    if total <= 0:
        return {"positive": 0, "neutral": 0, "negative": 0}
    positive = round(counts.get("positive", 0) * 100 / total)
    neutral = round(counts.get("neutral", 0) * 100 / total)
    negative = max(0, 100 - positive - neutral)
    if negative < 0 or positive + neutral > 100:
        neutral = max(0, 100 - positive)
        negative = max(0, 100 - positive - neutral)
    return {"positive": positive, "neutral": neutral, "negative": negative}
