"""Воспроизводимый экспериментальный стенд «ЛитТренд» (Этап 3).

Стенд прогоняет витрину в нескольких условиях (контур, лимит, офлайн/живой),
замеряет время по этапам, объём записей, долю пропусков и качество выдачи
(precision@k, MRR, nDCG) на детерминированном наборе тестовых запросов,
а также долю верифицированных фактов в карточках «Почему».
"""

from __future__ import annotations

import csv
import json
import math
import platform
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from src import config as project_config
from src.api import repository
from src.olap.db import OlapDatabase
from src.trends import STREAM_LABELS, relevance
from src.trends.clusters import load_clusters
from src.utils.paths import display_path

SIZE_LIMITS: dict[str, int] = {"small": 10, "medium": 50, "full": 200}
DEFAULT_SIZES: tuple[str, ...] = ("small", "medium", "full")
DEFAULT_CONTOURS: tuple[str, ...] = ("all", "ru", "world")
DEFAULT_SEARCH_CONDITIONS: tuple[str, ...] = ("baseline", "relevance", "include_service")
IR_K = 5


@dataclass(frozen=True, slots=True)
class IRQuery:
    """Тестовый запрос с эталонным множеством релевантных книг."""

    query: str
    relevant_ids: frozenset[str]


@dataclass(frozen=True, slots=True)
class Scenario:
    """Одно условие прогона витрины."""

    name: str
    contour: str
    limit: int
    include_service: bool = False
    sort: str = "rank"
    group: str = "none"


@dataclass(frozen=True, slots=True)
class SearchCondition:
    """Условие прогона вторичного поиска: режим фильтрации и способ ранжирования."""

    name: str
    include_service: bool
    sort: str
    group: str


SEARCH_CONDITIONS: dict[str, SearchCondition] = {
    "baseline": SearchCondition(name="baseline", include_service=False, sort="rank", group="none"),
    "relevance": SearchCondition(
        name="relevance", include_service=False, sort="relevance", group="relevance"
    ),
    "include_service": SearchCondition(
        name="include_service", include_service=True, sort="rank", group="none"
    ),
}


@dataclass(slots=True)
class StageTimer:
    """Замер времени по этапам."""

    timings_ms: dict[str, float] = field(default_factory=dict)

    def measure(self, stage: str, func: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        try:
            return func()
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            self.timings_ms[stage] = round(elapsed, 3)


def precision_at_k(retrieved: Sequence[str], relevant: frozenset[str], k: int = IR_K) -> float:
    """Доля релевантных среди первых ``k`` результатов."""
    if k <= 0:
        return 0.0
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / len(top)


def recall_at_k(retrieved: Sequence[str], relevant: frozenset[str], k: int = IR_K) -> float:
    """Доля найденных релевантных книг среди первых ``k`` результатов."""
    if not relevant:
        return 0.0
    top = retrieved[:k]
    return sum(1 for item in top if item in relevant) / len(relevant)


def reciprocal_rank(retrieved: Sequence[str], relevant: frozenset[str]) -> float:
    """Обратный ранг первого релевантного результата."""
    for index, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], relevant: frozenset[str], k: int = IR_K) -> float:
    """nDCG@k с бинарной релевантностью."""
    top = retrieved[:k]
    dcg = sum(
        1.0 / math.log2(index + 1) for index, item in enumerate(top, start=1) if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / math.log2(index + 1) for index in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def build_test_queries(db: OlapDatabase, limit: int) -> list[IRQuery]:
    """Строит детерминированный набор запросов из заголовков снимка.

    Запросом служит самое длинное слово названия, эталон — сама книга.
    Частичный запрос возвращает и другие книги, поэтому precision@k и MRR
    становятся содержательными, а не тождественно равными единице.
    """
    rows = db.query(
        """
        SELECT book_id, title
        FROM dim_book
        WHERE COALESCE(quality_status, 'ok') = 'ok'
          AND LENGTH(TRIM(title)) >= 4
        ORDER BY book_id
        LIMIT ?
        """,
        [limit],
    )
    queries: list[IRQuery] = []
    for row in rows:
        title = str(row["title"]).strip()
        tokens = [token for token in re.split(r"[^\w]+", title.lower(), flags=re.UNICODE) if token]
        significant = [token for token in tokens if len(token) >= 4]
        query = max(significant, key=len) if significant else title
        if len(query) < 4:
            continue
        queries.append(IRQuery(query=query, relevant_ids=frozenset({str(row["book_id"])})))
    return queries


def _evaluate_search(
    db: OlapDatabase,
    queries: Sequence[IRQuery],
    limit: int,
    *,
    include_service: bool = False,
    sort: str = "rank",
) -> dict[str, float]:
    if not queries:
        return {
            "queries": 0.0,
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
        }
    precision = recall = mrr = ndcg = 0.0
    for query in queries:
        hits = repository.search_books(
            db, query.query, limit, include_service=include_service, sort=sort
        )
        retrieved = [str(hit["book_id"]) for hit in hits]
        precision += precision_at_k(retrieved, query.relevant_ids)
        recall += recall_at_k(retrieved, query.relevant_ids)
        mrr += reciprocal_rank(retrieved, query.relevant_ids)
        ndcg += ndcg_at_k(retrieved, query.relevant_ids)
    total = len(queries)
    return {
        "queries": float(total),
        "precision_at_k": round(precision / total, 4),
        "recall_at_k": round(recall / total, 4),
        "mrr": round(mrr / total, 4),
        "ndcg_at_k": round(ndcg / total, 4),
    }


def _verification_stats(db: OlapDatabase, book_ids: Sequence[str]) -> dict[str, Any]:
    verified = total = 0
    cards = 0
    for book_id in book_ids:
        card = repository.load_card(db, book_id)
        if card is None:
            continue
        cards += 1
        verified += int(card.get("claims_verified") or 0)
        total += int(card.get("claims_total") or 0)
    return {
        "cards": cards,
        "claims_verified": verified,
        "claims_total": total,
        "verified_share": round(verified / total, 4) if total else 0.0,
    }


def _count_missing(items: Sequence[Mapping[str, Any]], key: str) -> int:
    return sum(1 for item in items if not item.get(key))


def run_scenario(
    db: OlapDatabase,
    scenario: Scenario,
    queries: Sequence[IRQuery],
) -> dict[str, Any]:
    """Прогоняет одно условие витрины и возвращает метрики скорости, объёма и качества."""
    timer = StageTimer()

    now = timer.measure(
        "trends_now",
        lambda: repository.load_trend_books(
            db, repository.NOW_STREAMS, scenario.limit, contour=scenario.contour
        ),
    )
    rising = timer.measure(
        "trends_rising",
        lambda: repository.load_trend_books(
            db, repository.RISING_STREAMS, scenario.limit, contour=scenario.contour
        ),
    )
    directions = timer.measure(
        "directions",
        lambda: repository.load_directions(db, scenario.limit, contour=scenario.contour),
    )
    clusters = timer.measure(
        "clusters", lambda: load_clusters(db, contour=scenario.contour, limit=scenario.limit)
    )
    search = timer.measure(
        "search",
        lambda: _evaluate_search(
            db,
            queries,
            scenario.limit,
            include_service=scenario.include_service,
            sort=scenario.sort,
        ),
    )
    relevance_search = timer.measure(
        "search_relevance",
        lambda: _evaluate_search(db, queries, scenario.limit, sort="relevance"),
    )

    book_ids = [str(item["book_id"]) for item in now]
    verification = timer.measure("explain", lambda: _verification_stats(db, book_ids))
    timer.measure("serialize", lambda: json.dumps(now, ensure_ascii=False))

    total_items = len(now) + len(rising) + len(directions) + len(clusters.get("clusters", []))
    degradation = {
        "opinion_missing": _count_missing(now, "opinion"),
        "explain_missing": _count_missing(now, "has_explain"),
        "items": len(now),
    }
    degradation["opinion_missing_share"] = (
        round(degradation["opinion_missing"] / len(now), 4) if now else 0.0
    )
    degradation["explain_missing_share"] = (
        round(degradation["explain_missing"] / len(now), 4) if now else 0.0
    )

    return {
        "name": scenario.name,
        "contour": scenario.contour,
        "limit": scenario.limit,
        "include_service": scenario.include_service,
        "sort": scenario.sort,
        "group": scenario.group,
        "timings_ms": timer.timings_ms,
        "stage_buckets": _stage_buckets(timer.timings_ms),
        "counts": {
            "trends_now": len(now),
            "trends_rising": len(rising),
            "directions": len(directions),
            "clusters": int(clusters.get("count") or 0),
            "total_items": total_items,
            "queries": len(queries),
        },
        "degradation": degradation,
        "ir": search,
        "ir_relevance": relevance_search,
        "verification": verification,
    }


def _stage_buckets(timings: Mapping[str, float]) -> dict[str, float]:
    """Сводит замеры по этапам в три группы: сбор/кэш, обработка, формирование ответа."""
    collect = timings.get("collect", 0.0)
    process_keys = (
        "trends_now",
        "trends_rising",
        "directions",
        "clusters",
        "search",
        "search_relevance",
        "explain",
    )
    process = sum(timings.get(key, 0.0) for key in process_keys)
    respond = timings.get("serialize", 0.0)
    return {
        "collect_ms": round(collect, 3),
        "process_ms": round(process, 3),
        "respond_ms": round(respond, 3),
    }


def run_search_condition(
    db: OlapDatabase,
    condition: SearchCondition,
    queries: Sequence[IRQuery],
    *,
    limit: int = SIZE_LIMITS["full"],
) -> dict[str, Any]:
    """Прогоняет одно условие вторичного поиска и сравнивает ранжирование."""
    timer = StageTimer()
    baseline = timer.measure(
        "baseline",
        lambda: _evaluate_search(db, queries, limit, sort="rank"),
    )
    result = timer.measure(
        "condition",
        lambda: _evaluate_search(
            db,
            queries,
            limit,
            include_service=condition.include_service,
            sort=condition.sort,
        ),
    )
    groups = timer.measure(
        "grouping",
        lambda: _group_counts(db, queries, limit, condition),
    )
    return {
        "name": condition.name,
        "include_service": condition.include_service,
        "sort": condition.sort,
        "group": condition.group,
        "limit": limit,
        "timings_ms": timer.timings_ms,
        "ir": result,
        "ir_baseline": baseline,
        "groups": groups,
    }


def _group_counts(
    db: OlapDatabase,
    queries: Sequence[IRQuery],
    limit: int,
    condition: SearchCondition,
) -> list[dict[str, Any]]:
    if condition.group == "none" or not queries:
        return []
    aggregated: dict[str, int] = {}
    for query in queries:
        hits = repository.search_books(
            db,
            query.query,
            limit,
            include_service=condition.include_service,
            sort=condition.sort,
        )
        for group in relevance.build_groups(hits, condition.group, STREAM_LABELS):
            aggregated[group["key"]] = aggregated.get(group["key"], 0) + int(group["count"])
    return [
        {"key": key, "count": count}
        for key, count in sorted(aggregated.items(), key=lambda item: (-item[1], item[0]))
    ]


def _environment() -> dict[str, Any]:
    env: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        import torch  # noqa: PLC0415

        env["torch"] = torch.__version__
        env["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - окружение без torch допустимо
        env["torch"] = None
        env["cuda_available"] = False
    return env


def _dataset_info(db: OlapDatabase, db_path: Path) -> dict[str, Any]:
    as_of = db.scalar("SELECT MAX(as_of) FROM mart_book_trend")
    manifest = repository.load_snapshot_manifest()
    return {
        "db": display_path(db_path),
        "as_of": int(as_of) if as_of is not None else None,
        "schema_version": project_config.SCHEMA_VERSION,
        "manifest": manifest,
    }


def run_experiment(
    db_path: Path,
    *,
    sizes: Sequence[str] = DEFAULT_SIZES,
    contours: Sequence[str] = DEFAULT_CONTOURS,
    queries_limit: int = 30,
    search_conditions: Sequence[str] = DEFAULT_SEARCH_CONDITIONS,
) -> dict[str, Any]:
    """Полный прогон стенда по всем условиям витрины и поиска."""
    db = OlapDatabase(db_path, read_only=True)
    try:
        queries = build_test_queries(db, queries_limit)
        scenarios: list[dict[str, Any]] = []
        for size in sizes:
            limit = SIZE_LIMITS.get(size, SIZE_LIMITS["medium"])
            for contour in contours:
                scenario = Scenario(name=f"{size}:{contour}", contour=contour, limit=limit)
                scenarios.append(run_scenario(db, scenario, queries))
        conditions = [
            run_search_condition(db, SEARCH_CONDITIONS[name], queries)
            for name in search_conditions
            if name in SEARCH_CONDITIONS
        ]
        report = {
            "environment": _environment(),
            "dataset": _dataset_info(db, db_path),
            "queries": [
                {"query": query.query, "relevant": sorted(query.relevant_ids)} for query in queries
            ],
            "scenarios": scenarios,
            "search_conditions": conditions,
            "summary": _summarize(scenarios, conditions),
        }
    finally:
        db.close()
    return report


def _summarize(
    scenarios: Sequence[Mapping[str, Any]],
    conditions: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    if not scenarios:
        return {}
    best_ir = max(scenarios, key=lambda item: item["ir"]["ndcg_at_k"])
    slowest = max(scenarios, key=lambda item: sum(item["timings_ms"].values()))
    summary: dict[str, Any] = {
        "scenarios": len(scenarios),
        "best_ir_scenario": best_ir["name"],
        "best_ndcg_at_k": best_ir["ir"]["ndcg_at_k"],
        "slowest_scenario": slowest["name"],
        "slowest_total_ms": round(sum(slowest["timings_ms"].values()), 3),
    }
    if conditions:
        best_condition = max(conditions, key=lambda item: item["ir"]["ndcg_at_k"])
        summary["best_search_condition"] = best_condition["name"]
        summary["best_search_ndcg_at_k"] = best_condition["ir"]["ndcg_at_k"]
        summary["baseline_ndcg_at_k"] = next(
            (
                condition["ir"]["ndcg_at_k"]
                for condition in conditions
                if condition["name"] == "baseline"
            ),
            None,
        )
    return summary


async def run_live_probe(
    titles: Sequence[str],
    *,
    max_reviews: int = 5,
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Точечно прогоняет живой поиск по названиям для сравнения с офлайн-снимком."""
    from src.api.config import ApiSettings
    from src.api.live import run_live_search
    from src.collectors.base import HttpClient

    settings = ApiSettings(
        db_path=project_config.DEMO_DB_PATH,
        enable_live=True,
        default_limit=50,
        live_max_reviews=max_reviews,
        live_timeout_seconds=timeout,
    )
    results: list[dict[str, Any]] = []
    async with HttpClient(timeout=timeout) as client:
        for title in titles:
            started = time.perf_counter()
            try:
                payload = await run_live_search(client, title, None, settings)
                elapsed = round((time.perf_counter() - started) * 1000.0, 3)
                results.append(
                    {
                        "title": title,
                        "status": "ok",
                        "elapsed_ms": elapsed,
                        "degraded": payload.get("degraded", []),
                        "review_count": sum(
                            int(source.get("review_count") or 0)
                            for source in payload.get("sources", [])
                        ),
                    }
                )
            except Exception as error:  # noqa: BLE001 - живой источник может быть недоступен
                elapsed = round((time.perf_counter() - started) * 1000.0, 3)
                results.append(
                    {
                        "title": title,
                        "status": "degraded",
                        "elapsed_ms": elapsed,
                        "error": type(error).__name__,
                    }
                )
    return {"titles": list(titles), "results": results}


def write_reports(report: Mapping[str, Any], output_dir: Path) -> dict[str, Path]:
    """Сохраняет отчёт в JSON, Markdown и CSV (сценарии и условия поиска)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "experiment_report.json"
    md_path = output_dir / "experiment_report.md"
    csv_path = output_dir / "experiment_scenarios.csv"
    search_csv_path = output_dir / "experiment_search_conditions.csv"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    _write_csv(report, csv_path)
    _write_search_csv(report, search_csv_path)
    return {
        "json": json_path,
        "markdown": md_path,
        "csv": csv_path,
        "search_csv": search_csv_path,
    }


def _render_markdown(report: Mapping[str, Any]) -> str:
    lines: list[str] = ["# Отчёт эксперимента «ЛитТренд»", ""]
    env = report.get("environment", {})
    dataset = report.get("dataset", {})
    lines.append(f"- Дата: {env.get('generated_at')}")
    lines.append(
        f"- Python: {env.get('python')} · torch: {env.get('torch')} · CUDA: {env.get('cuda_available')}"
    )
    lines.append(
        f"- Снимок: {dataset.get('db')} · срез {dataset.get('as_of')} · схема v{dataset.get('schema_version')}"
    )
    lines.append(f"- Тестовых запросов: {len(report.get('queries', []))}")
    lines.append("")
    lines.append("## Качество поиска (precision@k, MRR, nDCG)")
    lines.append("")
    lines.append("| Сценарий | Контур | Лимит | precision@k | recall@k | MRR | nDCG@k |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for scenario in report.get("scenarios", []):
        ir = scenario["ir"]
        lines.append(
            f"| {scenario['name']} | {scenario['contour']} | {scenario['limit']} | "
            f"{ir['precision_at_k']} | {ir['recall_at_k']} | {ir['mrr']} | {ir['ndcg_at_k']} |"
        )
    lines.append("")
    lines.append("## Скорость по этапам (мс) и объём")
    lines.append("")
    lines.append(
        "| Сценарий | trends_now | trends_rising | directions | clusters | search | explain | всего записей |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for scenario in report.get("scenarios", []):
        timings = scenario["timings_ms"]
        lines.append(
            f"| {scenario['name']} | {timings.get('trends_now')} | {timings.get('trends_rising')} | "
            f"{timings.get('directions')} | {timings.get('clusters')} | {timings.get('search')} | "
            f"{timings.get('explain')} | {scenario['counts']['total_items']} |"
        )
    lines.append("")
    lines.append("## Сводка по этапам (мс): сбор/кэш, обработка, ответ")
    lines.append("")
    lines.append(
        "| Сценарий | сбор/кэш | обработка (OLAP/NLP/ранжирование) | ответ | всего записей |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    for scenario in report.get("scenarios", []):
        buckets = scenario.get("stage_buckets", {})
        lines.append(
            f"| {scenario['name']} | {buckets.get('collect_ms')} | {buckets.get('process_ms')} | "
            f"{buckets.get('respond_ms')} | {scenario['counts']['total_items']} |"
        )
    lines.append("")
    lines.append("## Условия вторичного поиска")
    lines.append("")
    lines.append(
        "| Условие | фильтр | сортировка | precision@k | recall@k | MRR | nDCG@k | nDCG@k (baseline) |"
    )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for condition in report.get("search_conditions", []):
        ir = condition["ir"]
        baseline = condition.get("ir_baseline", {})
        lines.append(
            f"| {condition['name']} | include_service={condition['include_service']} | "
            f"{condition['sort']} | {ir['precision_at_k']} | {ir['recall_at_k']} | {ir['mrr']} | "
            f"{ir['ndcg_at_k']} | {baseline.get('ndcg_at_k')} |"
        )
    lines.append("")
    live = report.get("live")
    if live:
        lines.append("## Живой запрос (сеть)")
        lines.append("")
        lines.append("| Название | статус | мс | отзывов | деградация |")
        lines.append("| --- | --- | --- | --- | --- |")
        for item in live.get("results", []):
            lines.append(
                f"| {item.get('title')} | {item.get('status')} | {item.get('elapsed_ms')} | "
                f"{item.get('review_count', '')} | {', '.join(item.get('degraded', []) or [])} |"
            )
        lines.append("")
    lines.append("## Пропуски и верификация фактов")
    lines.append("")
    lines.append("| Сценарий | нет мнений | нет карточки | verified share | карточек |")
    lines.append("| --- | --- | --- | --- | --- |")
    for scenario in report.get("scenarios", []):
        deg = scenario["degradation"]
        ver = scenario["verification"]
        lines.append(
            f"| {scenario['name']} | {deg['opinion_missing_share']} | {deg['explain_missing_share']} | "
            f"{ver['verified_share']} | {ver['cards']} |"
        )
    lines.append("")
    summary = report.get("summary", {})
    lines.append("## Итог")
    lines.append("")
    lines.append(
        f"- Лучший nDCG@k: {summary.get('best_ndcg_at_k')} (сценарий {summary.get('best_ir_scenario')})"
    )
    lines.append(
        f"- Самый медленный сценарий: {summary.get('slowest_scenario')} "
        f"({summary.get('slowest_total_ms')} мс по всем этапам)"
    )
    if summary.get("best_search_condition"):
        lines.append(
            f"- Лучшее условие поиска: {summary.get('best_search_condition')} "
            f"(nDCG@k {summary.get('best_search_ndcg_at_k')} против baseline "
            f"{summary.get('baseline_ndcg_at_k')})"
        )
    lines.append("")
    return "\n".join(lines)


def _write_csv(report: Mapping[str, Any], path: Path) -> None:
    fieldnames = [
        "scenario",
        "contour",
        "limit",
        "include_service",
        "sort",
        "group",
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
        "trends_now_ms",
        "trends_rising_ms",
        "directions_ms",
        "clusters_ms",
        "search_ms",
        "explain_ms",
        "collect_ms",
        "process_ms",
        "respond_ms",
        "total_items",
        "queries",
        "opinion_missing_share",
        "explain_missing_share",
        "verified_share",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for scenario in report.get("scenarios", []):
            timings = scenario["timings_ms"]
            buckets = scenario.get("stage_buckets", {})
            ir = scenario["ir"]
            writer.writerow(
                {
                    "scenario": scenario["name"],
                    "contour": scenario["contour"],
                    "limit": scenario["limit"],
                    "include_service": scenario.get("include_service", False),
                    "sort": scenario.get("sort", "rank"),
                    "group": scenario.get("group", "none"),
                    "precision_at_k": ir["precision_at_k"],
                    "recall_at_k": ir["recall_at_k"],
                    "mrr": ir["mrr"],
                    "ndcg_at_k": ir["ndcg_at_k"],
                    "trends_now_ms": timings.get("trends_now"),
                    "trends_rising_ms": timings.get("trends_rising"),
                    "directions_ms": timings.get("directions"),
                    "clusters_ms": timings.get("clusters"),
                    "search_ms": timings.get("search"),
                    "explain_ms": timings.get("explain"),
                    "collect_ms": buckets.get("collect_ms"),
                    "process_ms": buckets.get("process_ms"),
                    "respond_ms": buckets.get("respond_ms"),
                    "total_items": scenario["counts"]["total_items"],
                    "queries": scenario["counts"].get("queries"),
                    "opinion_missing_share": scenario["degradation"]["opinion_missing_share"],
                    "explain_missing_share": scenario["degradation"]["explain_missing_share"],
                    "verified_share": scenario["verification"]["verified_share"],
                }
            )


def _write_search_csv(report: Mapping[str, Any], path: Path) -> None:
    fieldnames = [
        "condition",
        "include_service",
        "sort",
        "group",
        "limit",
        "precision_at_k",
        "recall_at_k",
        "mrr",
        "ndcg_at_k",
        "baseline_ndcg_at_k",
        "baseline_search_ms",
        "condition_search_ms",
        "grouping_ms",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for condition in report.get("search_conditions", []):
            timings = condition.get("timings_ms", {})
            ir = condition["ir"]
            baseline = condition.get("ir_baseline", {})
            writer.writerow(
                {
                    "condition": condition["name"],
                    "include_service": condition["include_service"],
                    "sort": condition["sort"],
                    "group": condition["group"],
                    "limit": condition["limit"],
                    "precision_at_k": ir["precision_at_k"],
                    "recall_at_k": ir["recall_at_k"],
                    "mrr": ir["mrr"],
                    "ndcg_at_k": ir["ndcg_at_k"],
                    "baseline_ndcg_at_k": baseline.get("ndcg_at_k"),
                    "baseline_search_ms": timings.get("baseline"),
                    "condition_search_ms": timings.get("condition"),
                    "grouping_ms": timings.get("grouping"),
                }
            )
