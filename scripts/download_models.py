"""Загрузка модели тональности в локальный каталог для офлайн-демонстрации."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.config import SENTIMENT_MODEL_DIR, SENTIMENT_MODEL_ID  # noqa: E402

LOGGER = logging.getLogger("scripts.download_models")

WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")


def has_weights(directory: Path) -> bool:
    return any((directory / name).exists() for name in WEIGHT_FILES)


def download_sentiment_model(
    model_id: str = SENTIMENT_MODEL_ID,
    target_dir: Path = SENTIMENT_MODEL_DIR,
    force: bool = False,
) -> Path:
    """Скачивает веса и токенизатор модели в ``target_dir``."""
    if target_dir.exists() and has_weights(target_dir) and not force:
        LOGGER.info("Модель уже загружена: %s", target_dir)
        return target_dir

    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as error:
        raise SystemExit("Установите ML-зависимости: pip install -r requirements-ml.txt") from error

    LOGGER.info("Загрузка модели %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)

    target_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(target_dir)
    model.save_pretrained(target_dir)

    if not has_weights(target_dir):
        raise SystemExit(f"После загрузки в {target_dir} нет файлов весов")
    LOGGER.info("Модель сохранена: %s", target_dir)
    return target_dir


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Загрузка локальной модели тональности")
    parser.add_argument("--model-id", default=SENTIMENT_MODEL_ID)
    parser.add_argument("--target", type=Path, default=SENTIMENT_MODEL_DIR)
    parser.add_argument("--force", action="store_true", help="Скачать заново")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    try:
        download_sentiment_model(args.model_id, args.target, args.force)
    except SystemExit:
        raise
    except Exception as error:  # noqa: BLE001 - CLI должен вернуть понятный код
        LOGGER.error("Не удалось загрузить модель: %s", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
