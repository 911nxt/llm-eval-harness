"""Runtime configuration powered by Pydantic BaseSettings."""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration for llm-eval-harness."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    EVAL_DB_PATH: str = Field(default="data/eval_runs.db")
    DEFAULT_CONCURRENCY: int = Field(default=4, ge=1, le=64)
    DEFAULT_SUITE_PATH: str = Field(default="suites/core_ai_benchmark.yaml")

    OPENAI_BASE_URL: str = Field(default="")
    OPENAI_API_KEY: str = Field(default="")

    JUDGE_BASE_URL: str = Field(default="")
    JUDGE_API_KEY: str = Field(default="")
    JUDGE_MODEL: str = Field(default="gpt-4o-mini")

    MAX_SCORE_DROP: float = Field(default=0.03, ge=0.0, le=1.0)
    MAX_LATENCY_INCREASE_PCT: float = Field(default=25.0, ge=0.0)
    MAX_COST_INCREASE_PCT: float = Field(default=25.0, ge=0.0)
