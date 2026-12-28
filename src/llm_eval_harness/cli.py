"""Command-line interface for llm-eval-harness (run, compare, serve)."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import uvicorn

from llm_eval_harness.config import Settings
from llm_eval_harness.providers import (
    ModelProvider,
    OpenAICompatibleProvider,
    SimulatedModelRegistry,
)
from llm_eval_harness.regression import compare_runs
from llm_eval_harness.reporter import render_html_leaderboard, render_markdown_summary
from llm_eval_harness.runner import EvalRunner, load_suite
from llm_eval_harness.scorers import build_scorer_registry
from llm_eval_harness.store import EvalStore


def _resolve_providers(model_names: list[str], settings: Settings) -> dict[str, ModelProvider]:
    registry = SimulatedModelRegistry()
    simulated_names = set(registry.list_models())
    providers: dict[str, ModelProvider] = {}
    for name in model_names:
        cleaned = name.strip()
        if not cleaned:
            continue
        if cleaned in simulated_names:
            providers[cleaned] = registry.get(cleaned)
        elif settings.OPENAI_BASE_URL.strip():
            providers[cleaned] = OpenAICompatibleProvider(
                cleaned,
                base_url=settings.OPENAI_BASE_URL,
                api_key=settings.OPENAI_API_KEY,
            )
        else:
            raise SystemExit(
                f"Unknown offline model '{cleaned}'. Choose from {sorted(simulated_names)} "
                "or set OPENAI_BASE_URL."
            )
    return providers


def _cmd_run(args: argparse.Namespace) -> int:
    settings = Settings()
    suite = load_suite(args.suite)
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    providers = _resolve_providers(model_names, settings)
    scorers = build_scorer_registry(
        judge_base_url=settings.JUDGE_BASE_URL,
        judge_api_key=settings.JUDGE_API_KEY,
        judge_model=settings.JUDGE_MODEL,
    )
    runner = EvalRunner(providers=providers, scorers=scorers, concurrency=args.concurrency)
    run = asyncio.run(
        runner.run_suite(suite, models=model_names, run_id=args.run_id, notes=args.notes)
    )

    store = EvalStore(args.db)
    try:
        store.save_run(run)
    finally:
        store.close()

    print(f"\nRun saved: {run.run_id} (suite={run.suite_name}, db={args.db})\n")
    print(render_markdown_summary(run))
    print()

    if args.html:
        out_path = Path(args.html)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_html_leaderboard(run), encoding="utf-8")
        print(f"HTML leaderboard written to {out_path}")

    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    store = EvalStore(args.db)
    try:
        baseline = store.get_run(args.baseline)
        candidate = store.get_run(args.candidate)
    finally:
        store.close()

    if baseline is None:
        print(f"Baseline run not found: {args.baseline}", file=sys.stderr)
        return 2
    if candidate is None:
        print(f"Candidate run not found: {args.candidate}", file=sys.stderr)
        return 2

    report = compare_runs(
        baseline,
        candidate,
        baseline_model=args.baseline_model,
        candidate_model=args.candidate_model,
        max_score_drop=args.max_drop,
        max_latency_increase_pct=args.max_latency_pct,
        max_cost_increase_pct=args.max_cost_pct,
    )
    print(report.summary)
    for d in report.diffs:
        flag = "REGRESSED" if d.regressed else "OK"
        print(
            f"  [{flag}] {d.metric}: {d.baseline} -> {d.candidate} "
            f"(delta={d.delta:+}, {d.pct_change:+.1f}%) {d.reason}"
        )
    if report.newly_broken_case_ids:
        print(f"  Newly broken cases: {', '.join(report.newly_broken_case_ids)}")

    return 0 if report.passed else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    uvicorn.run(
        "llm_eval_harness.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    settings = Settings()
    parser = argparse.ArgumentParser(
        prog="llm-eval-harness",
        description="LLM Evaluation, Multi-Model Benchmarking & CI Regression Gate CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Execute a YAML evaluation suite across models.")
    run_p.add_argument("--suite", required=True, help="Path to YAML eval suite file.")
    run_p.add_argument(
        "--models",
        default="frontier-pro,balanced-mini,fast-legacy",
        help="Comma-separated model names.",
    )
    run_p.add_argument("--html", default="", help="Optional output path for HTML leaderboard.")
    run_p.add_argument("--db", default=settings.EVAL_DB_PATH, help="SQLite run store path.")
    run_p.add_argument("--run-id", default=None, help="Optional explicit run ID.")
    run_p.add_argument("--notes", default="", help="Optional run notes.")
    run_p.add_argument("--concurrency", type=int, default=settings.DEFAULT_CONCURRENCY)

    cmp_p = sub.add_parser("compare", help="Compare candidate vs baseline run (CI gate).")
    cmp_p.add_argument("--baseline", required=True, help="Baseline run ID.")
    cmp_p.add_argument("--candidate", required=True, help="Candidate run ID.")
    cmp_p.add_argument("--baseline-model", default=None, help="Model name in baseline run.")
    cmp_p.add_argument("--candidate-model", default=None, help="Model name in candidate run.")
    cmp_p.add_argument("--max-drop", type=float, default=settings.MAX_SCORE_DROP)
    cmp_p.add_argument(
        "--max-latency-pct", type=float, default=settings.MAX_LATENCY_INCREASE_PCT
    )
    cmp_p.add_argument("--max-cost-pct", type=float, default=settings.MAX_COST_INCREASE_PCT)
    cmp_p.add_argument("--db", default=settings.EVAL_DB_PATH, help="SQLite run store path.")

    srv_p = sub.add_parser("serve", help="Launch FastAPI eval dashboard server.")
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8000)
    srv_p.add_argument("--reload", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        raise SystemExit(_cmd_run(args))
    if args.command == "compare":
        raise SystemExit(_cmd_compare(args))
    if args.command == "serve":
        raise SystemExit(_cmd_serve(args))


if __name__ == "__main__":
    main()
