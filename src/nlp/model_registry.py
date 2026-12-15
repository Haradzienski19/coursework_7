"""Реестр моделей сравнения: базовые sklearn и опциональные нейросети."""

from __future__ import annotations

import importlib.util
import platform
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from src.nlp.models import (
    LstmClassifier,
    TfidfLinearSvmModel,
    TfidfLogRegModel,
    TfidfNaiveBayesModel,
    finetune_bert,
)

Factory = Callable[..., Any]


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Описание модели и условий её запуска."""

    name: str
    label: str
    family: str
    requires: tuple[str, ...]
    factory: Factory
    reason: str | None = None

    @property
    def available(self) -> bool:
        return all(_module_available(module) for module in self.requires) and not self.reason

    def build(self, **kwargs: Any) -> Any:
        return self.factory(**kwargs)

    def unavailable_reason(self) -> str | None:
        if self.reason:
            return self.reason
        missing = [module for module in self.requires if not _module_available(module)]
        if missing:
            return "не установлены зависимости: " + ", ".join(missing)
        return None


MODEL_SPECS: dict[str, ModelSpec] = {
    "logreg": ModelSpec(
        name="logreg",
        label="TF-IDF + LogisticRegression",
        family="linear",
        requires=("sklearn",),
        factory=lambda **kwargs: TfidfLogRegModel(random_state=kwargs.get("random_state", 42)),
    ),
    "nb": ModelSpec(
        name="nb",
        label="TF-IDF + MultinomialNB",
        family="bayes",
        requires=("sklearn",),
        factory=lambda **kwargs: TfidfNaiveBayesModel(),
    ),
    "svm": ModelSpec(
        name="svm",
        label="TF-IDF + LinearSVC",
        family="linear",
        requires=("sklearn",),
        factory=lambda **kwargs: TfidfLinearSvmModel(random_state=kwargs.get("random_state", 42)),
    ),
    "lstm": ModelSpec(
        name="lstm",
        label="BiLSTM (PyTorch)",
        family="neural",
        requires=("torch",),
        factory=lambda **kwargs: LstmClassifier(random_state=kwargs.get("random_state", 42)),
    ),
    "bert": ModelSpec(
        name="bert",
        label="DistilBERT (transformers)",
        family="transformer",
        requires=("torch", "transformers"),
        factory=lambda **kwargs: _BertFactory(),
        reason=None,
    ),
}


class _BertFactory:
    """Отложенный вызов файнтюна BERT: аргументы передаются в fit-проход."""

    def __call__(self, records, model_id: str = "distilbert-base-uncased", **kwargs):  # type: ignore[no-untyped-def]
        return finetune_bert(records, model_id=model_id, **kwargs)


def resolve_model(name: str) -> ModelSpec | None:
    aliases = {
        "logistic": "logreg",
        "logistic_regression": "logreg",
        "naive_bayes": "nb",
        "linear_svm": "svm",
    }
    return MODEL_SPECS.get(aliases.get(name.lower(), name.lower()))


def build_model(name: str, **kwargs: Any) -> Any:
    spec = resolve_model(name)
    if spec is None:
        raise ValueError(f"Неизвестная модель: {name}")
    if not spec.available:
        raise RuntimeError(spec.unavailable_reason())
    return spec.build(**kwargs)


def describe_environment() -> dict[str, Any]:
    """Фиксирует окружение, в котором получены метрики."""
    import numpy
    import sklearn

    environment: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "sklearn": sklearn.__version__,
        "torch": None,
        "transformers": None,
    }
    if _module_available("torch"):
        import torch

        environment["torch"] = torch.__version__
    if _module_available("transformers"):
        import transformers

        environment["transformers"] = transformers.__version__
    return environment
