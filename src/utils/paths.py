"""Представление путей в отчётах без привязки к машине разработчика."""

from __future__ import annotations

from pathlib import Path

from src.config import BASE_DIR


def display_path(path: str | Path | None, base: str | Path = BASE_DIR) -> str | None:
    """Возвращает путь относительно корня проекта, если он внутри него.

    Абсолютные пути к локальным датасетам и снимкам не должны попадать в
    коммитируемые отчёты: они ломают воспроизводимость на другой машине.
    """
    if path is None:
        return None
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError:
        resolved = candidate
    try:
        return resolved.relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def resolve_project_path(path: str | Path, base: str | Path = BASE_DIR) -> Path:
    """Разрешает относительный путь от корня проекта."""
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else Path(base) / candidate
