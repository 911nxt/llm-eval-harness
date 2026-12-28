"""FastAPI service powering the Interactive LLM Eval Leaderboard Dashboard."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from llm_eval_harness import __version__
from llm_eval_harness.config import Settings
from llm_eval_harness.models import EvalRun, RegressionGateReport
from llm_eval_harness.providers import (
    ModelProvider,
    OpenAICompatibleProvider,
    SimulatedModelRegistry,
)
from llm_eval_harness.regression import compare_runs
from llm_eval_harness.runner import EvalRunner, load_suite
from llm_eval_harness.scorers import build_scorer_registry
from llm_eval_harness.store import EvalStore

STATIC_DIR = Path(__file__).resolve().parent / "static"
DASHBOARD_HTML_PATH = STATIC_DIR / "index.html"


class ExecuteRunRequest(BaseModel):
    """Payload accepted by POST /api/runs/execute."""

    suite_path: str | None = None
    models: list[str] = Field(
        default_factory=lambda: ["frontier-pro", "balanced-mini", "fast-legacy"],
        min_length=1,
    )
    concurrency: int = Field(default=6, ge=1, le=32)
    notes: str = ""


def _resolve_providers(model_names: list[str], settings: Settings) -> dict[str, ModelProvider]:
    registry = SimulatedModelRegistry()
    simulated = set(registry.list_models())
    providers: dict[str, ModelProvider] = {}
    for name in model_names:
        if name in simulated:
            providers[name] = registry.get(name)
        elif settings.OPENAI_BASE_URL.strip():
            providers[name] = OpenAICompatibleProvider(
                name,
                base_url=settings.OPENAI_BASE_URL,
                api_key=settings.OPENAI_API_KEY,
            )
        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown offline model '{name}'. Available: {sorted(simulated)}. "
                    "Set OPENAI_BASE_URL to evaluate external models."
                ),
            )
    return providers


def create_app(
    settings: Settings | None = None,
    *,
    store: EvalStore | None = None,
) -> FastAPI:
    """Create and configure the FastAPI eval harness application."""
    cfg = settings or Settings()
    eval_store = store or EvalStore(cfg.EVAL_DB_PATH)
    registry = SimulatedModelRegistry()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if store is None:
                eval_store.close()

    app = FastAPI(
        title="llm-eval-harness",
        description=(
            "Declarative LLM evaluation, multi-model benchmarking, and CI regression "
            "gate platform with live leaderboard UI."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.store = eval_store

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def dashboard() -> HTMLResponse:
        if not DASHBOARD_HTML_PATH.exists():
            raise HTTPException(status_code=500, detail="Dashboard static asset missing.")
        return HTMLResponse(content=DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "available_offline_models": registry.list_models(),
            "default_suite": cfg.DEFAULT_SUITE_PATH,
        }

    @app.get("/api/runs")
    async def list_runs(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        runs = eval_store.list_runs(limit=limit)
        return {"runs": runs, "total": len(runs)}

    @app.get("/api/runs/{run_id}", response_model=EvalRun)
    async def get_run(run_id: str) -> EvalRun:
        run = eval_store.get_run(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return run

    @app.post("/api/runs/execute", response_model=EvalRun)
    async def execute_run(payload: ExecuteRunRequest) -> EvalRun:
        suite_file = Path(payload.suite_path or cfg.DEFAULT_SUITE_PATH)
        if not suite_file.exists():
            raise HTTPException(status_code=404, detail=f"Suite file not found: {suite_file}")
        suite = load_suite(suite_file)
        providers = _resolve_providers(payload.models, cfg)
        scorers = build_scorer_registry(
            judge_base_url=cfg.JUDGE_BASE_URL,
            judge_api_key=cfg.JUDGE_API_KEY,
            judge_model=cfg.JUDGE_MODEL,
        )
        runner = EvalRunner(
            providers=providers,
            scorers=scorers,
            concurrency=payload.concurrency,
        )
        run = await runner.run_suite(suite, models=payload.models, notes=payload.notes)
        eval_store.save_run(run)
        return run

    @app.get("/api/compare", response_model=RegressionGateReport)
    async def compare(
        baseline: str = Query(..., description="Baseline run ID"),
        candidate: str = Query(..., description="Candidate run ID"),
        baseline_model: str | None = Query(default=None),
        candidate_model: str | None = Query(default=None),
        max_drop: float = Query(default=cfg.MAX_SCORE_DROP, ge=0.0, le=1.0),
        max_latency_pct: float = Query(default=cfg.MAX_LATENCY_INCREASE_PCT, ge=0.0),
        max_cost_pct: float = Query(default=cfg.MAX_COST_INCREASE_PCT, ge=0.0),
    ) -> RegressionGateReport:
        base_run = eval_store.get_run(baseline)
        cand_run = eval_store.get_run(candidate)
        if base_run is None:
            raise HTTPException(status_code=404, detail=f"Baseline run '{baseline}' not found.")
        if cand_run is None:
            raise HTTPException(status_code=404, detail=f"Candidate run '{candidate}' not found.")
        try:
            return compare_runs(
                base_run,
                cand_run,
                baseline_model=baseline_model,
                candidate_model=candidate_model,
                max_score_drop=max_drop,
                max_latency_increase_pct=max_latency_pct,
                max_cost_increase_pct=max_cost_pct,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
