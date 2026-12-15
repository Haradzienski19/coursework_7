"""Проверки экспериментального стенда: метрики, сценарии и отчёты."""

from pathlib import Path

from src.evaluation.harness import (
    SEARCH_CONDITIONS,
    IRQuery,
    Scenario,
    build_test_queries,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    run_scenario,
    run_search_condition,
    write_reports,
)
from src.olap.db import OlapDatabase


def test_precision_recall_mrr_ndcg() -> None:
    relevant = frozenset({"b2"})
    retrieved = ["b1", "b2", "b3"]
    assert precision_at_k(retrieved, relevant, k=2) == 0.5
    assert recall_at_k(retrieved, relevant, k=2) == 1.0
    assert reciprocal_rank(retrieved, relevant) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=3) <= 1.0
    assert precision_at_k([], relevant) == 0.0
    assert ndcg_at_k(["b1"], frozenset(), k=3) == 0.0


def test_build_test_queries_from_snapshot(seeded_db: OlapDatabase) -> None:
    queries = build_test_queries(seeded_db, 10)
    assert queries
    assert all(isinstance(query, IRQuery) for query in queries)
    assert all(query.relevant_ids for query in queries)


def test_run_scenario_reports_metrics(seeded_db: OlapDatabase) -> None:
    queries = build_test_queries(seeded_db, 5)
    result = run_scenario(seeded_db, Scenario(name="small:all", contour="all", limit=5), queries)
    assert result["name"] == "small:all"
    assert set(result["timings_ms"]) >= {"trends_now", "search", "explain"}
    assert result["counts"]["trends_now"] >= 0
    assert "precision_at_k" in result["ir"]
    assert "precision_at_k" in result["ir_relevance"]
    assert "opinion_missing_share" in result["degradation"]
    assert "verified_share" in result["verification"]
    assert set(result["stage_buckets"]) == {"collect_ms", "process_ms", "respond_ms"}


def test_run_search_condition_reports_ranking_modes(seeded_db: OlapDatabase) -> None:
    queries = build_test_queries(seeded_db, 5)
    baseline = run_search_condition(seeded_db, SEARCH_CONDITIONS["baseline"], queries)
    relevance = run_search_condition(seeded_db, SEARCH_CONDITIONS["relevance"], queries)
    assert baseline["sort"] == "rank"
    assert relevance["sort"] == "relevance"
    for result in (baseline, relevance):
        assert set(result["ir"]) >= {"precision_at_k", "recall_at_k", "mrr", "ndcg_at_k"}
        assert "ndcg_at_k" in result["ir_baseline"]
    assert relevance["ir"]["ndcg_at_k"] >= baseline["ir"]["ndcg_at_k"] - 0.5


def test_search_conditions_registry_is_consistent() -> None:
    for name, condition in SEARCH_CONDITIONS.items():
        assert condition.name == name
        assert condition.sort in {"rank", "relevance"}


def test_write_reports_creates_files(tmp_path: Path) -> None:
    report = {
        "environment": {"generated_at": "2026-01-01T00:00:00", "python": "3.11", "torch": None},
        "dataset": {"db": "demo.duckdb", "as_of": 20260101, "schema_version": 5},
        "queries": [{"query": "Новая книга", "relevant": ["b1"]}],
        "scenarios": [
            {
                "name": "small:all",
                "contour": "all",
                "limit": 10,
                "timings_ms": {"trends_now": 1.0, "search": 2.0, "explain": 0.5},
                "counts": {"trends_now": 3, "total_items": 5},
                "degradation": {
                    "opinion_missing_share": 0.5,
                    "explain_missing_share": 0.5,
                },
                "ir": {
                    "queries": 1.0,
                    "precision_at_k": 1.0,
                    "recall_at_k": 1.0,
                    "mrr": 1.0,
                    "ndcg_at_k": 1.0,
                },
                "verification": {"cards": 1, "verified_share": 1.0},
            }
        ],
        "summary": {
            "best_ir_scenario": "small:all",
            "best_ndcg_at_k": 1.0,
            "slowest_scenario": "small:all",
            "slowest_total_ms": 3.5,
        },
    }
    paths = write_reports(report, tmp_path)
    assert paths["json"].exists()
    assert paths["markdown"].exists()
    assert paths["csv"].exists()
    assert "small:all" in paths["markdown"].read_text(encoding="utf-8")
    assert "small:all" in paths["csv"].read_text(encoding="utf-8")
