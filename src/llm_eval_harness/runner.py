"""Async concurrent evaluation runner and YAML suite loader."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path

import yaml

from llm_eval_harness.models import (
    CaseResult,
    EvalCase,
    EvalRun,
    EvalSuite,
    MetricScore,
    ModelRunSummary,
)
from llm_eval_harness.providers import ModelProvider
from llm_eval_harness.scorers import Scorer, build_scorer_registry


def load_suite(path: str | Path) -> EvalSuite:
    """Load and validate an EvalSuite from a YAML file."""
    suite_path = Path(path)
    raw = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid eval suite YAML in {suite_path}")
    return EvalSuite.model_validate(raw)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def _summarize_model(model: str, results: list[CaseResult]) -> ModelRunSummary:
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    accuracy_pct = round((passed / total * 100.0) if total else 0.0, 2)
    avg_score = round((sum(r.weighted_score for r in results) / total) if total else 0.0, 4)

    json_scores = [
        m.passed
        for r in results
        for m in r.metrics
        if m.name == "json_schema"
    ]
    json_validity_pct = (
        round((sum(1 for ok in json_scores if ok) / len(json_scores)) * 100.0, 2)
        if json_scores
        else None
    )

    faith_scores = [
        m.score
        for r in results
        for m in r.metrics
        if m.name == "groundedness"
    ]
    faithfulness_avg = (
        round(sum(faith_scores) / len(faith_scores), 4) if faith_scores else None
    )

    latencies = [r.latency_ms for r in results]
    total_cost = round(sum(r.cost_usd for r in results), 6)
    avg_lat = round((sum(latencies) / len(latencies)) if latencies else 0.0, 2)

    cat_buckets: dict[str, list[float]] = {}
    for r in results:
        cat_buckets.setdefault(r.category, []).append(r.weighted_score)
    category_scores = {
        cat: round(sum(vals) / len(vals), 4) for cat, vals in sorted(cat_buckets.items())
    }

    return ModelRunSummary(
        model=model,
        total_cases=total,
        passed_cases=passed,
        accuracy_pct=accuracy_pct,
        avg_score=avg_score,
        json_validity_pct=json_validity_pct,
        faithfulness_avg=faithfulness_avg,
        total_cost_usd=total_cost,
        avg_latency_ms=avg_lat,
        p50_latency_ms=_percentile(latencies, 50.0),
        p95_latency_ms=_percentile(latencies, 95.0),
        category_scores=category_scores,
    )


class EvalRunner:
    """Executes an EvalSuite concurrently across one or more ModelProviders."""

    def __init__(
        self,
        *,
        providers: dict[str, ModelProvider],
        scorers: dict[str, Scorer] | None = None,
        concurrency: int = 4,
    ) -> None:
        self.providers = providers
        self.scorers = scorers or build_scorer_registry()
        self.concurrency = max(1, concurrency)

    def _grade_case(
        self,
        suite: EvalSuite,
        case: EvalCase,
        output: str,
    ) -> tuple[list[MetricScore], float, bool]:
        if not case.scorers:
            return [], 1.0, True

        metric_scores: list[MetricScore] = []
        weighted_sum = 0.0
        total_weight = 0.0
        for spec in case.scorers:
            scorer = self.scorers.get(spec.type)
            if scorer is None:
                raise KeyError(f"Unknown scorer type '{spec.type}' in case '{case.id}'")
            ms = scorer.score(
                case,
                output,
                weight=spec.weight,
                threshold=spec.threshold,
                params=spec.params,
            )
            metric_scores.append(ms)
            weighted_sum += ms.score * spec.weight
            total_weight += spec.weight

        final_score = round((weighted_sum / total_weight) if total_weight > 0.0 else 0.0, 4)
        all_passed = final_score >= suite.pass_threshold and all(m.passed for m in metric_scores)
        return metric_scores, final_score, all_passed

    async def _eval_single(
        self,
        sem: asyncio.Semaphore,
        suite: EvalSuite,
        provider: ModelProvider,
        case: EvalCase,
    ) -> CaseResult:
        async with sem:
            try:
                resp = await provider.generate(case)
                metrics, weighted_score, passed = self._grade_case(suite, case, resp.output)
                return CaseResult(
                    case_id=case.id,
                    category=case.category,
                    model=provider.model_name,
                    prompt=case.prompt,
                    expected=case.expected,
                    output=resp.output,
                    weighted_score=weighted_score,
                    passed=passed,
                    metrics=metrics,
                    latency_ms=resp.latency_ms,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    cost_usd=resp.cost_usd,
                )
            except Exception as exc:
                return CaseResult(
                    case_id=case.id,
                    category=case.category,
                    model=provider.model_name,
                    prompt=case.prompt,
                    expected=case.expected,
                    output="",
                    weighted_score=0.0,
                    passed=False,
                    metrics=[],
                    latency_ms=0.0,
                    error=str(exc),
                )

    async def run_suite(
        self,
        suite: EvalSuite,
        *,
        models: list[str] | None = None,
        run_id: str | None = None,
        notes: str = "",
    ) -> EvalRun:
        target_models = models or list(self.providers.keys())
        sem = asyncio.Semaphore(self.concurrency)
        tasks = []
        for model_name in target_models:
            provider = self.providers.get(model_name)
            if provider is None:
                raise KeyError(f"Model provider '{model_name}' not configured")
            for case in suite.cases:
                tasks.append(self._eval_single(sem, suite, provider, case))

        all_results = await asyncio.gather(*tasks)

        summaries: list[ModelRunSummary] = []
        for model_name in target_models:
            model_results = [r for r in all_results if r.model == model_name]
            summaries.append(_summarize_model(model_name, model_results))

        return EvalRun(
            run_id=run_id or f"run-{uuid.uuid4().hex[:10]}",
            suite_name=suite.name,
            suite_version=suite.version,
            created_at=time.time(),
            notes=notes,
            pass_threshold=suite.pass_threshold,
            models=summaries,
            cases=list(all_results),
        )
