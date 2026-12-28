"""Persistent SQLite storage for historical evaluation runs and case results."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from llm_eval_harness.models import CaseResult, EvalRun, MetricScore, ModelRunSummary


class EvalStore:
    """Thread-safe SQLite store persisting EvalRun summaries and CaseResult rows."""

    def __init__(self, db_path: str | Path = "data/eval_runs.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    suite_name TEXT NOT NULL,
                    suite_version TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    pass_threshold REAL NOT NULL,
                    models_json TEXT NOT NULL
                );
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS case_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    case_id TEXT NOT NULL,
                    category TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt TEXT NOT NULL,
                    expected TEXT NOT NULL DEFAULT '',
                    output TEXT NOT NULL,
                    weighted_score REAL NOT NULL,
                    passed INTEGER NOT NULL,
                    metrics_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    error TEXT,
                    FOREIGN KEY (run_id) REFERENCES runs (run_id) ON DELETE CASCADE
                );
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_case_results_run "
                "ON case_results (run_id, model);"
            )

    def save_run(self, run: EvalRun) -> None:
        """Persist or replace an EvalRun and all its case-level results."""
        models_json = json.dumps([m.model_dump() for m in run.models], ensure_ascii=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO runs (
                    run_id, suite_name, suite_version, created_at,
                    notes, pass_threshold, models_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run.run_id,
                    run.suite_name,
                    run.suite_version,
                    run.created_at,
                    run.notes,
                    run.pass_threshold,
                    models_json,
                ),
            )
            self._conn.execute("DELETE FROM case_results WHERE run_id = ?", (run.run_id,))
            rows = [
                (
                    run.run_id,
                    c.case_id,
                    c.category,
                    c.model,
                    c.prompt,
                    c.expected,
                    c.output,
                    c.weighted_score,
                    1 if c.passed else 0,
                    json.dumps([m.model_dump() for m in c.metrics], ensure_ascii=False),
                    c.latency_ms,
                    c.prompt_tokens,
                    c.completion_tokens,
                    c.cost_usd,
                    c.error,
                )
                for c in run.cases
            ]
            self._conn.executemany(
                """
                INSERT INTO case_results (
                    run_id, case_id, category, model, prompt, expected, output,
                    weighted_score, passed, metrics_json, latency_ms,
                    prompt_tokens, completion_tokens, cost_usd, error
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return lightweight run metadata sorted newest first."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT run_id, suite_name, suite_version, created_at,
                       notes, pass_threshold, models_json
                FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results: list[dict[str, Any]] = []
        for row in rows:
            models = [ModelRunSummary.model_validate(m) for m in json.loads(row["models_json"])]
            results.append(
                {
                    "run_id": row["run_id"],
                    "suite_name": row["suite_name"],
                    "suite_version": row["suite_version"],
                    "created_at": row["created_at"],
                    "notes": row["notes"],
                    "pass_threshold": row["pass_threshold"],
                    "models": [m.model_dump() for m in models],
                }
            )
        return results

    def get_run(self, run_id: str) -> EvalRun | None:
        """Load a full EvalRun including all CaseResults by run_id."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT run_id, suite_name, suite_version, created_at,
                       notes, pass_threshold, models_json
                FROM runs
                WHERE run_id = ?
                """,
                (run_id,),
            ).fetchone()
            if row is None:
                return None

            case_rows = self._conn.execute(
                """
                SELECT case_id, category, model, prompt, expected, output,
                       weighted_score, passed, metrics_json, latency_ms,
                       prompt_tokens, completion_tokens, cost_usd, error
                FROM case_results
                WHERE run_id = ?
                ORDER BY id ASC
                """,
                (run_id,),
            ).fetchall()

        models = [ModelRunSummary.model_validate(m) for m in json.loads(row["models_json"])]
        cases = [
            CaseResult(
                case_id=cr["case_id"],
                category=cr["category"],
                model=cr["model"],
                prompt=cr["prompt"],
                expected=cr["expected"],
                output=cr["output"],
                weighted_score=cr["weighted_score"],
                passed=bool(cr["passed"]),
                metrics=[MetricScore.model_validate(m) for m in json.loads(cr["metrics_json"])],
                latency_ms=cr["latency_ms"],
                prompt_tokens=cr["prompt_tokens"],
                completion_tokens=cr["completion_tokens"],
                cost_usd=cr["cost_usd"],
                error=cr["error"],
            )
            for cr in case_rows
        ]
        return EvalRun(
            run_id=row["run_id"],
            suite_name=row["suite_name"],
            suite_version=row["suite_version"],
            created_at=row["created_at"],
            notes=row["notes"],
            pass_threshold=row["pass_threshold"],
            models=models,
            cases=cases,
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
