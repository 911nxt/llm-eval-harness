"""Run the 20-case demo benchmark across all 3 offline model profiles."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from llm_eval_harness.models import EvalSuite  # noqa: E402
from llm_eval_harness.providers import SimulatedModelRegistry  # noqa: E402
from llm_eval_harness.regression import compare_runs  # noqa: E402
from llm_eval_harness.reporter import (  # noqa: E402
    render_html_leaderboard,
    render_markdown_summary,
)
from llm_eval_harness.runner import EvalRunner, load_suite  # noqa: E402
from llm_eval_harness.store import EvalStore  # noqa: E402


async def run_demo() -> None:
    suite_path = PROJECT_ROOT / "suites" / "core_ai_benchmark.yaml"
    suite: EvalSuite = load_suite(suite_path)
    models = ["frontier-pro", "balanced-mini", "fast-legacy"]
    registry = SimulatedModelRegistry()
    runner = EvalRunner(providers={m: registry.get(m) for m in models}, concurrency=6)

    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "demo_eval.db"
        store = EvalStore(db_path)
        try:
            run = await runner.run_suite(suite, models=models, notes="demo multi-model benchmark")
            store.save_run(run)

            # Build single-model slices for CI regression gate demo (frontier-pro vs fast-legacy)
            baseline_run = run.model_copy(
                update={
                    "run_id": f"{run.run_id}-baseline",
                    "models": [m for m in run.models if m.model == "frontier-pro"],
                    "cases": [c for c in run.cases if c.model == "frontier-pro"],
                }
            )
            candidate_run = run.model_copy(
                update={
                    "run_id": f"{run.run_id}-candidate",
                    "models": [m for m in run.models if m.model == "fast-legacy"],
                    "cases": [c for c in run.cases if c.model == "fast-legacy"],
                }
            )
            store.save_run(baseline_run)
            store.save_run(candidate_run)

            gate = compare_runs(
                baseline_run,
                candidate_run,
                max_score_drop=0.03,
                max_latency_increase_pct=25.0,
                max_cost_increase_pct=25.0,
            )

            print(f"\nSuite: {suite.name} ({len(suite.cases)} cases, models={models})\n")
            print(render_markdown_summary(run))
            print(
                f"\nCI Regression Gate (frontier-pro -> fast-legacy): "
                f"{'PASS' if gate.passed else 'FAIL'} | "
                f"score delta={gate.score_delta:+.4f} | "
                f"newly broken cases={len(gate.newly_broken_case_ids)}"
            )

            html = render_html_leaderboard(run, regression=gate)
            html_out = Path(tmpdir) / "leaderboard.html"
            html_out.write_text(html, encoding="utf-8")
            assert "<svg" in html and "frontier-pro" in html and "fast-legacy" in html
            print(f"HTML Leaderboard verified ({len(html):,} bytes, inline SVG charts ok).\n")
        finally:
            store.close()


if __name__ == "__main__":
    asyncio.run(run_demo())
