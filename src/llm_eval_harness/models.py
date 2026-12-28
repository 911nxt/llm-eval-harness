"""Strict Pydantic v2 schemas for eval suites, runs, scores, and regression gates."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ScorerSpec(BaseModel):
    """Declarative scorer configuration attached to an EvalCase."""

    model_config = ConfigDict(extra="ignore")

    type: str
    weight: float = Field(default=1.0, gt=0.0)
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    params: dict[str, Any] = Field(default_factory=dict)


class EvalCase(BaseModel):
    """Single benchmark test case loaded from YAML."""

    id: str
    category: str = "general"
    prompt: str
    expected: str = ""
    context: str = ""
    scorers: list[ScorerSpec] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalSuite(BaseModel):
    """Collection of eval cases with suite-level pass criteria."""

    name: str
    version: str = "1.0.0"
    description: str = ""
    pass_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    cases: list[EvalCase] = Field(min_length=1)


class MetricScore(BaseModel):
    """Individual scorer output for one model/case pair."""

    name: str
    score: float = Field(ge=0.0, le=1.0)
    weight: float = Field(default=1.0, gt=0.0)
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    passed: bool
    reason: str = ""


class CaseResult(BaseModel):
    """Full execution and grading result for one case on one model."""

    case_id: str
    category: str
    model: str
    prompt: str
    expected: str = ""
    output: str
    weighted_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    metrics: list[MetricScore] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    error: str | None = None


class ModelRunSummary(BaseModel):
    """Aggregate benchmark metrics for a single model within an EvalRun."""

    model: str
    total_cases: int
    passed_cases: int
    accuracy_pct: float
    avg_score: float
    json_validity_pct: float | None = None
    faithfulness_avg: float | None = None
    total_cost_usd: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    category_scores: dict[str, float] = Field(default_factory=dict)


class EvalRun(BaseModel):
    """Persisted multi-model evaluation run."""

    run_id: str
    suite_name: str
    suite_version: str = "1.0.0"
    created_at: float
    notes: str = ""
    pass_threshold: float = 0.75
    models: list[ModelRunSummary] = Field(default_factory=list)
    cases: list[CaseResult] = Field(default_factory=list)


class RegressionDiff(BaseModel):
    """Metric-level delta between baseline and candidate runs."""

    metric: str
    baseline: float
    candidate: float
    delta: float
    pct_change: float
    regressed: bool
    reason: str = ""


class RegressionGateReport(BaseModel):
    """CI pass/fail verdict comparing candidate vs baseline runs."""

    baseline_run_id: str
    candidate_run_id: str
    baseline_model: str
    candidate_model: str
    passed: bool
    score_delta: float
    latency_pct_change: float
    cost_pct_change: float
    max_score_drop: float
    max_latency_increase_pct: float
    max_cost_increase_pct: float
    diffs: list[RegressionDiff] = Field(default_factory=list)
    newly_broken_case_ids: list[str] = Field(default_factory=list)
    newly_fixed_case_ids: list[str] = Field(default_factory=list)
    summary: str = ""
