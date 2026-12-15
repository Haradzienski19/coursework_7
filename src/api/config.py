"""Настройки REST API витрины «ЛитТренд»."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from src import config as project_config


def _env_flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "", "false", "no", "off"}


def _default_db_path() -> Path:
    override = os.getenv("LITTREND_DB")
    if override:
        return Path(override).expanduser().resolve()
    if project_config.DEMO_DB_PATH.exists():
        return project_config.DEMO_DB_PATH
    return project_config.OLAP_DB_PATH


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """Параметры витрины: источник снимка и лимиты живого режима."""

    db_path: Path
    enable_live: bool
    default_limit: int
    live_max_reviews: int
    live_timeout_seconds: float

    @classmethod
    def from_env(cls) -> ApiSettings:
        return cls(
            db_path=_default_db_path(),
            enable_live=_env_flag("API_ENABLE_LIVE", True),
            default_limit=int(os.getenv("API_DEFAULT_LIMIT", "50")),
            live_max_reviews=int(os.getenv("API_LIVE_MAX_REVIEWS", "20")),
            live_timeout_seconds=float(os.getenv("API_LIVE_TIMEOUT_SECONDS", "30")),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "db_path": str(self.db_path),
            "enable_live": self.enable_live,
            "default_limit": self.default_limit,
            "live_max_reviews": self.live_max_reviews,
            "live_timeout_seconds": self.live_timeout_seconds,
        }
