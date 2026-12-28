"""Tests for CI regression gate logic."""

from __future__ import annotations

from llm_eval_harness.models import CaseResult, EvalRun, ModelRunSummary
from llm_eval_harness.regression import compare_runs


def _build_run(
    run_id: str,
    model: str,
    *,
    avg_score: float,
    accuracy_pct: float,
    p95_ms: float,
    cost_usd: float,
    case_passes: dict[str, bool],
) -> EvalRun:
    cases = [
        CaseResult(
            case_id=cid,
            category="general",
            model=model,
            prompt="p",
            output="o",
            weighted_score=1.0 if ok else 0.2,
            passed=ok,
            latency_ms=p95_ms,
            cost_usd=cost_usd / max(1, len(case_passes)),
        )
        for cid, ok in case_passes.items()
    ]
    summary = ModelRunSummary(
        model=model,
        total_cases=len(cases),
        passed_cases=sum(1 for ok in case_passes.values() if ok),
        accuracy_pct=accuracy_pct,
        avg_score=avg_score,
        json_validity_pct=100.0,
        faithfulness_avg=0.95,
        total_cost_usd=cost_usd,
        avg_latency_ms=p95_ms,
        p50_latency_ms=p95_ms,
        p95_latency_ms=p95_ms,
    )
    return EvalRun(
        run_id=run_id,
        suite_name="test-suite",
        created_at=1000.0,
        models=[summary],
        cases=cases,
    )


def test_compare_runs_passes_when_within_thresholds() -> None:
    base = _build_run(
        "base", "m1", avg_score=0.95, accuracy_pct=95.0, p95_ms=50.0, cost_usd=0.01,
        case_passes={"c1": True, "c2": True},
    )
    cand = _build_run(
        "cand", "m1", avg_score=0.94, accuracy_pct=95.0, p95_ms=55.0, cost_usd=0.011,
        case_passes={"c1": True, "c2": True},
    )
    report = compare_runs(
        base, cand, max_score_drop=0.03, max_latency_increase_pct=25.0, max_cost_increase_pct=25.0
    )
    assert report.passed is True
    assert report.newly_broken_case_ids == []


def test_compare_runs_flags_score_drop_and_broken_cases() -> None:
    base = _build_run(
        "base", "frontier", avg_score=0.96, accuracy_pct=100.0, p95_ms=70.0, cost_usd=0.02,
        case_passes={"c1": True, "c2": True, "c3": True},
    )
    cand = _build_run(
        "cand", "legacy", avg_score=0.65, accuracy_pct=66.7, p95_ms=25.0, cost_usd=0.005,
        case_passes={"c1": True, "c2": False, "c3": False},
    )
    report = compare_runs(base, cand, max_score_drop=0.03)
    assert report.passed is False
    assert report.score_delta == -0.31
    assert report.newly_broken_case_ids == ["c2", "c3"]


def test_compare_runs_flags_latency_and_cost_regressions() -> None:
    base = _build_run(
        "base", "m1", avg_score=0.90, accuracy_pct=90.0, p95_ms=50.0, cost_usd=0.01,
        case_passes={"c1": True},
    )
    cand = _build_run(
        "cand", "m1", avg_score=0.90, accuracy_pct=90.0, p95_ms=80.0, cost_usd=0.02,
        case_passes={"c1": True},
    )
    report = compare_runs(
        base, cand, max_score_drop=0.03, max_latency_increase_pct=25.0, max_cost_increase_pct=25.0
    )
    assert report.passed is False
    regressed_metrics = {d.metric for d in report.diffs if d.regressed}
    assert "p95_latency_ms" in regressed_metrics
    assert "total_cost_usd" in regressed_metrics
