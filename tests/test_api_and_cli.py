"""Integration tests for FastAPI endpoints, dashboard HTML, and CLI exit codes."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from llm_eval_harness.api import create_app
from llm_eval_harness.cli import main as cli_main
from llm_eval_harness.config import Settings

SUITE_PATH = Path(__file__).resolve().parents[1] / "suites" / "core_ai_benchmark.yaml"


def test_fastapi_dashboard_execute_list_and_compare(tmp_path: Path) -> None:
    cfg = Settings(
        EVAL_DB_PATH=str(tmp_path / "api.db"),
        DEFAULT_SUITE_PATH=str(SUITE_PATH),
    )
    with TestClient(create_app(settings=cfg)) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "text/html" in root.headers["content-type"]
        assert "llm-eval-harness" in root.text

        health = client.get("/health")
        assert health.status_code == 200
        assert "frontier-pro" in health.json()["available_offline_models"]

        exec_resp = client.post(
            "/api/runs/execute",
            json={"models": ["frontier-pro", "fast-legacy"], "concurrency": 6},
        )
        assert exec_resp.status_code == 200
        run = exec_resp.json()
        run_id = run["run_id"]
        assert len(run["cases"]) == 40

        runs_list = client.get("/api/runs")
        assert runs_list.status_code == 200
        assert runs_list.json()["total"] == 1

        detail = client.get(f"/api/runs/{run_id}")
        assert detail.status_code == 200
        assert detail.json()["run_id"] == run_id

        assert client.get("/api/runs/does-not-exist").status_code == 404

        cmp_fail = client.get(
            "/api/compare",
            params={
                "baseline": run_id,
                "candidate": run_id,
                "baseline_model": "frontier-pro",
                "candidate_model": "fast-legacy",
                "max_drop": 0.03,
            },
        )
        assert cmp_fail.status_code == 200
        assert cmp_fail.json()["passed"] is False

        cmp_pass = client.get(
            "/api/compare",
            params={
                "baseline": run_id,
                "candidate": run_id,
                "baseline_model": "frontier-pro",
                "candidate_model": "frontier-pro",
                "max_drop": 0.03,
            },
        )
        assert cmp_pass.status_code == 200
        assert cmp_pass.json()["passed"] is True


def test_cli_run_html_and_compare_exit_codes(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.db"
    html_path = tmp_path / "leaderboard.html"

    try:
        cli_main(
            [
                "run",
                "--suite", str(SUITE_PATH),
                "--models", "frontier-pro,fast-legacy",
                "--run-id", "cli-run-1",
                "--db", str(db_path),
                "--html", str(html_path),
            ]
        )
    except SystemExit as exc:
        assert exc.code == 0

    assert html_path.exists()
    assert "<svg" in html_path.read_text(encoding="utf-8")

    # Self-comparison must exit 0.
    try:
        cli_main(
            [
                "compare",
                "--baseline", "cli-run-1",
                "--candidate", "cli-run-1",
                "--baseline-model", "frontier-pro",
                "--candidate-model", "frontier-pro",
                "--max-drop", "0.03",
                "--db", str(db_path),
            ]
        )
    except SystemExit as exc:
        assert exc.code == 0

    # frontier-pro -> fast-legacy regression must exit 1 for CI gating.
    try:
        cli_main(
            [
                "compare",
                "--baseline", "cli-run-1",
                "--candidate", "cli-run-1",
                "--baseline-model", "frontier-pro",
                "--candidate-model", "fast-legacy",
                "--max-drop", "0.03",
                "--db", str(db_path),
            ]
        )
    except SystemExit as exc:
        assert exc.code == 1
    else:
        raise AssertionError("Expected SystemExit(1) on regression failure")
