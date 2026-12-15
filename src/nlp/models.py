"""Модели классификации рейтинга отзыва и расчёт метрик."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.nlp.dataset import ReviewRecord
from src.nlp.labels import RATINGS

LOGGER = logging.getLogger(__name__)

NUM_CLASSES = len(RATINGS)


@dataclass(frozen=True, slots=True)
class EvaluationResult:
    """Метрики модели на тестовой части."""

    accuracy: float
    f1_macro: float
    f1_weighted: float
    confusion: list[list[int]]
    per_class_f1: dict[int, float]
    support: dict[int, int]
    predictions: list[int] = field(default_factory=list, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "accuracy": round(self.accuracy, 4),
            "f1_macro": round(self.f1_macro, 4),
            "f1_weighted": round(self.f1_weighted, 4),
            "per_class_f1": {str(key): round(value, 4) for key, value in self.per_class_f1.items()},
            "support": {str(key): value for key, value in self.support.items()},
            "confusion": self.confusion,
        }


def compute_class_weights(indices: Sequence[int], num_classes: int = NUM_CLASSES) -> list[float]:
    """Нормированные веса классов ``N / (K * count)``.

    В отличие от ``1 / count`` такие веса сохраняют масштаб функции потерь,
    поэтому обучение нейросети остаётся стабильным при дисбалансе.
    """
    if not indices:
        return [1.0] * num_classes
    counts = Counter(int(index) for index in indices)
    total = len(indices)
    weights: list[float] = []
    for index in range(num_classes):
        count = counts.get(index, 0)
        weights.append(total / (num_classes * count) if count else 0.0)
    return weights


def evaluate_predictions(y_true: Sequence[int], y_pred: Sequence[int]) -> EvaluationResult:
    """Считает метрики с акцентом на macro-F1."""
    if len(y_true) != len(y_pred):
        raise ValueError("Количество истинных и предсказанных меток не совпадает")

    labels = list(range(NUM_CLASSES))
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        int(label): float(report.get(str(label), {}).get("f1-score", 0.0)) for label in labels
    }
    support = {int(label): int(report.get(str(label), {}).get("support", 0)) for label in labels}
    return EvaluationResult(
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1_macro=float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        f1_weighted=float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
        confusion=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        per_class_f1=per_class,
        support=support,
        predictions=list(y_pred),
    )


class TfidfLogRegModel:
    """Быстрая базовая модель: TF-IDF + логистическая регрессия."""

    def __init__(
        self,
        max_features: int = 60_000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        random_state: int = 42,
    ) -> None:
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=max_features,
                        ngram_range=ngram_range,
                        min_df=min_df,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    def fit(self, records: Sequence[ReviewRecord]) -> TfidfLogRegModel:
        texts = [record.text for record in records]
        targets = [record.rating - 1 for record in records]
        self.pipeline.fit(texts, targets)
        return self

    def predict(self, records: Sequence[ReviewRecord]) -> list[int]:
        texts = [record.text for record in records]
        return [int(value) for value in self.pipeline.predict(texts)]


class TfidfNaiveBayesModel:
    """Лёгкий baseline: TF-IDF + MultinomialNB без весов классов."""

    def __init__(
        self,
        max_features: int = 40_000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
    ) -> None:
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=max_features,
                        ngram_range=ngram_range,
                        min_df=min_df,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        )

    def fit(self, records: Sequence[ReviewRecord]) -> TfidfNaiveBayesModel:
        self.pipeline.fit(
            [record.text for record in records],
            [record.rating - 1 for record in records],
        )
        return self

    def predict(self, records: Sequence[ReviewRecord]) -> list[int]:
        return [int(value) for value in self.pipeline.predict([r.text for r in records])]


class TfidfLinearSvmModel:
    """Лёгкий baseline: TF-IDF + LinearSVC с балансировкой классов."""

    def __init__(
        self,
        max_features: int = 60_000,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int = 2,
        random_state: int = 42,
    ) -> None:
        self.pipeline = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=max_features,
                        ngram_range=ngram_range,
                        min_df=min_df,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LinearSVC(
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=random_state,
                    ),
                ),
            ]
        )

    def fit(self, records: Sequence[ReviewRecord]) -> TfidfLinearSvmModel:
        self.pipeline.fit(
            [record.text for record in records],
            [record.rating - 1 for record in records],
        )
        return self

    def predict(self, records: Sequence[ReviewRecord]) -> list[int]:
        return [int(value) for value in self.pipeline.predict([r.text for r in records])]


def _optional_torch():
    try:
        import torch
    except ImportError as error:  # pragma: no cover - зависит от окружения
        raise RuntimeError("Для нейросетевых моделей установите requirements-ml.txt") from error
    return torch


def _resolve_torch_device(torch, preferred: str | None = None):
    if preferred is not None:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


_WHITESPACE_SPLIT = str.split


def _tokenize(text: str) -> list[str]:
    return _WHITESPACE_SPLIT(text.lower())


class Vocabulary:
    """Простой словарь для LSTM без внешних зависимостей."""

    PAD = "<pad>"
    UNK = "<unk>"

    def __init__(self, max_size: int = 30_000, min_freq: int = 2) -> None:
        self.max_size = max_size
        self.min_freq = min_freq
        self.token_to_id: dict[str, int] = {self.PAD: 0, self.UNK: 1}

    def build(self, texts: Sequence[str]) -> Vocabulary:
        counter: Counter[str] = Counter()
        for text in texts:
            counter.update(_tokenize(text))
        for token, freq in counter.most_common(self.max_size):
            if freq < self.min_freq:
                break
            self.token_to_id[token] = len(self.token_to_id)
        return self

    def encode(self, text: str, max_len: int = 256) -> list[int]:
        unknown = self.token_to_id[self.UNK]
        ids = [self.token_to_id.get(token, unknown) for token in _tokenize(text)][:max_len]
        return ids or [unknown]

    def __len__(self) -> int:
        return len(self.token_to_id)


class LstmClassifier:
    """LSTM с явной передачей весов классов в функцию потерь."""

    def __init__(
        self,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        epochs: int = 4,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        max_len: int = 256,
        random_state: int = 42,
        device: str | None = None,
    ) -> None:
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_len = max_len
        self.random_state = random_state
        self.device = device
        self.vocabulary = Vocabulary()
        self._model = None
        self._device = None

    def _build_network(self) -> Any:
        torch = _optional_torch()

        class _Network(torch.nn.Module):
            def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int, classes: int):
                super().__init__()
                self.embedding = torch.nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.lstm = torch.nn.LSTM(
                    embed_dim, hidden_dim, batch_first=True, bidirectional=True
                )
                self.dropout = torch.nn.Dropout(0.3)
                self.head = torch.nn.Linear(hidden_dim * 2, classes)

            def forward(self, inputs):  # type: ignore[no-untyped-def]
                embedded = self.dropout(self.embedding(inputs))
                outputs, _ = self.lstm(embedded)
                mask = (inputs != 0).unsqueeze(-1).float()
                summed = (outputs * mask).sum(dim=1)
                lengths = mask.sum(dim=1).clamp(min=1.0)
                pooled = summed / lengths
                return self.head(pooled)

        return _Network(len(self.vocabulary), self.embed_dim, self.hidden_dim, NUM_CLASSES)

    def _encode_batch(self, records: Sequence[ReviewRecord], device=None) -> tuple[Any, Any]:
        torch = _optional_torch()
        encoded = [self.vocabulary.encode(record.text, self.max_len) for record in records]
        width = max(len(ids) for ids in encoded)
        padded = [ids + [0] * (width - len(ids)) for ids in encoded]
        inputs = torch.tensor(padded, dtype=torch.long, device=device)
        targets = torch.tensor(
            [record.rating - 1 for record in records], dtype=torch.long, device=device
        )
        return inputs, targets

    def fit(self, records: Sequence[ReviewRecord]) -> LstmClassifier:
        torch = _optional_torch()
        torch.manual_seed(self.random_state)
        device = _resolve_torch_device(torch, self.device)
        self._device = device
        self.vocabulary.build([record.text for record in records])
        network = self._build_network().to(device)
        optimizer = torch.optim.Adam(network.parameters(), lr=self.learning_rate)
        weights = compute_class_weights([record.rating - 1 for record in records])
        criterion = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float, device=device)
        )

        indices = list(range(len(records)))
        rng = np.random.default_rng(self.random_state)
        network.train()
        for epoch in range(self.epochs):
            rng.shuffle(indices)
            total_loss = 0.0
            for start in range(0, len(indices), self.batch_size):
                batch = [records[index] for index in indices[start : start + self.batch_size]]
                if len(batch) < 2:
                    continue
                inputs, targets = self._encode_batch(batch, device)
                optimizer.zero_grad()
                logits = network(inputs)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
            LOGGER.info("LSTM эпоха %s/%s, loss=%.4f", epoch + 1, self.epochs, total_loss)

        self._model = network
        return self

    def predict(self, records: Sequence[ReviewRecord]) -> list[int]:
        if self._model is None:
            raise RuntimeError("Модель не обучена")
        torch = _optional_torch()
        device = self._device or _resolve_torch_device(torch, self.device)
        self._model.eval()
        predictions: list[int] = []
        with torch.no_grad():
            for start in range(0, len(records), self.batch_size):
                batch = records[start : start + self.batch_size]
                inputs, _ = self._encode_batch(batch, device)
                logits = self._model(inputs)
                predictions.extend(int(value) for value in logits.argmax(dim=1).tolist())
        return predictions


def finetune_bert(
    train: Sequence[ReviewRecord],
    model_id: str = "distilbert-base-uncased",
    epochs: int = 2,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 256,
    random_state: int = 42,
    device: str | None = None,
) -> Any:
    """Файнтюн DistilBERT с весами классов, переданными в loss.

    Возвращает объект с методом ``predict(records)``.
    """
    torch = _optional_torch()
    try:
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
        )
    except ImportError as error:  # pragma: no cover - зависит от окружения
        raise RuntimeError("Установите transformers из requirements-ml.txt") from error

    torch.manual_seed(random_state)
    resolved_device = _resolve_torch_device(torch, device)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=NUM_CLASSES)
    model.to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    weights = compute_class_weights([record.rating - 1 for record in train])
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(weights, dtype=torch.float, device=resolved_device)
    )

    indices = list(range(len(train)))
    rng = np.random.default_rng(random_state)
    model.train()
    for epoch in range(epochs):
        rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch = [train[index] for index in indices[start : start + batch_size]]
            encoded = tokenizer(
                [record.text for record in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(resolved_device) for key, value in encoded.items()}
            targets = torch.tensor(
                [record.rating - 1 for record in batch],
                dtype=torch.long,
                device=resolved_device,
            )
            optimizer.zero_grad()
            outputs = model(**encoded)
            # Ключевое исправление: используем logits и взвешенную функцию потерь,
            # а не outputs.loss без весов.
            loss = criterion(outputs.logits, targets)
            loss.backward()
            optimizer.step()
        LOGGER.info("BERT эпоха %s/%s завершена", epoch + 1, epochs)

    class _BertPredictor:
        def predict(self, records: Sequence[ReviewRecord]) -> list[int]:
            model.eval()
            predictions: list[int] = []
            with torch.no_grad():
                for start in range(0, len(records), batch_size):
                    batch = records[start : start + batch_size]
                    encoded = tokenizer(
                        [record.text for record in batch],
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                        return_tensors="pt",
                    )
                    encoded = {key: value.to(resolved_device) for key, value in encoded.items()}
                    logits = model(**encoded).logits
                    predictions.extend(int(value) for value in logits.argmax(dim=1).tolist())
            return predictions

    return _BertPredictor()
