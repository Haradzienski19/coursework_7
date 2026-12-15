"""Формирование таблицы сравнения ML-моделей из отчёта оценки."""

from __future__ import annotations

from typing import Any

PROTOCOLS: tuple[tuple[str, str], ...] = (
    ("leaked", "leaked (уязвимый)"),
    ("grouped_book", "grouped by book_id"),
    ("grouped_user", "grouped by user_id"),
)


def _metric(entry: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = entry.get(key)
    return value if isinstance(value, dict) else None


def build_comparison(report: dict[str, Any]) -> dict[str, Any]:
    """Возвращает строки таблицы и честный статус недоступных моделей."""
    models = report.get("models") or {}
    rows: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []

    if not isinstance(models, dict):
        return {"rows": rows, "unavailable": unavailable, "available": False}

    for name, entry in models.items():
        if not isinstance(entry, dict):
            continue
        status = entry.get("status", "ok")
        meta = {
            "model": name,
            "label": entry.get("label") or name,
            "family": entry.get("family"),
            "status": status,
            "reason": entry.get("reason"),
        }
        if status != "ok":
            unavailable.append(meta)
            continue
        for key, label in PROTOCOLS:
            metric = _metric(entry, key)
            if metric is None:
                continue
            rows.append(
                {
                    **meta,
                    "protocol": label,
                    "protocol_key": key,
                    "metric": metric,
                    "f1_macro_gap": entry.get("f1_macro_gap"),
                }
            )

    for name, reason in (report.get("models_unavailable") or {}).items():
        if any(item["model"] == name for item in unavailable):
            continue
        unavailable.append(
            {
                "model": name,
                "label": name,
                "family": None,
                "status": "skipped",
                "reason": reason,
            }
        )

    return {
        "rows": rows,
        "unavailable": unavailable,
        "available": bool(rows),
    }
