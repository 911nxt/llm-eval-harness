"""Tests for YAML suite parsing and concurrent async EvalRunner execution."""

from __future__ import annotations

import asyncio
from pathlib import Path

from llm_eval_harness.providers import SimulatedModelRegistry
from llm_eval_harness.runner import EvalRunner, load_suite

SUITE_PATH = Path(__file__).resolve().parents[1] / "suites" / "core_ai_benchmark.yaml"


def test_load_core_benchmark_suite() -> None:
    suite = load_suite(SUITE_PATH)
    assert suite.name == "core-ai-benchmark"
    assert len(suite.cases) == 20
    categories = {c.category for c in suite.cases}
    assert categories == {
        "json_extraction",
        "rag_faithfulness",
        "tool_sql_reasoning",
        "safety_refusal",
    }


def test_concurrent_runner_differentiates_model_profiles() -> None:
    suite = load_suite(SUITE_PATH)
    registry = SimulatedModelRegistry()
    models = ["frontier-pro", "balanced-mini", "fast-legacy"]
    runner = EvalRunner(providers={m: registry.get(m) for m in models}, concurrency=6)

    run = asyncio.run(runner.run_suite(suite, models=models, run_id="test-run-01"))
    assert run.run_id == "test-run-01"
    assert len(run.cases) == 60
    by_model = {m.model: m for m in run.models}

    assert by_model["frontier-pro"].accuracy_pct > by_model["balanced-mini"].accuracy_pct
    assert by_model["balanced-mini"].accuracy_pct > by_model["fast-legacy"].accuracy_pct
    assert by_model["frontier-pro"].total_cost_usd > by_model["balanced-mini"].total_cost_usd
    assert by_model["frontier-pro"].p95_latency_ms > by_model["fast-legacy"].p95_latency_ms
    assert by_model["frontier-pro"].json_validity_pct == 100.0
    assert (by_model["fast-legacy"].json_validity_pct or 0.0) < 100.0
