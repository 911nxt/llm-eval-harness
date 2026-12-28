"""Tests for SQLite EvalStore persistence and Markdown/HTML report generation."""

from __future__ import annotations

import asyncio
from pathlib import Path

from llm_eval_harness.providers import SimulatedModelRegistry
from llm_eval_harness.regression import compare_runs
from llm_eval_harness.reporter import render_html_leaderboard, render_markdown_summary
from llm_eval_harness.runner import EvalRunner, load_suite
from llm_eval_harness.store import EvalStore

SUITE_PATH = Path(__file__).resolve().parents[1] / "suites" / "core_ai_benchmark.yaml"


def test_store_roundtrip_and_reports(tmp_path: Path) -> None:
    suite = load_suite(SUITE_PATH)
    registry = SimulatedModelRegistry()
    runner = EvalRunner(
        providers={
            "frontier-pro": registry.get("frontier-pro"),
            "fast-legacy": registry.get("fast-legacy"),
        },
        concurrency=6,
    )
    run = asyncio.run(runner.run_suite(suite, run_id="persist-run-1", notes="unit test"))

    db_path = tmp_path / "runs.db"
    store1 = EvalStore(db_path)
    store1.save_run(run)
    store1.close()

    store2 = EvalStore(db_path)
    try:
        listing = store2.list_runs()
        assert len(listing) == 1
        assert listing[0]["run_id"] == "persist-run-1"

        loaded = store2.get_run("persist-run-1")
        assert loaded is not None
        assert len(loaded.cases) == 40
        assert len(loaded.models) == 2

        md = render_markdown_summary(loaded)
        assert "| **frontier-pro** |" in md
        assert "| **fast-legacy** |" in md

        gate = compare_runs(
            loaded,
            loaded,
            baseline_model="frontier-pro",
            candidate_model="fast-legacy",
            max_score_drop=0.03,
        )
        assert gate.passed is False

        html = render_html_leaderboard(loaded, regression=gate)
        assert "<svg" in html
        assert "CI GATE: FAIL" in html
        assert "case-row" in html
        assert "frontier-pro" in html
    finally:
        store2.close()
