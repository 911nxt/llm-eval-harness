# llm-eval-harness

[![CI](https://github.com/911nxt/llm-eval-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/911nxt/llm-eval-harness/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)](./Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

Declarative **LLM Evaluation, Multi-Model Benchmarking & CI Regression Gate Platform**. Define evaluation suites in YAML, run them asynchronously across multiple models, grade outputs with a composable library of deterministic and rubric-based scorers, persist historical runs in SQLite, enforce pass/fail **CI Regression Gates** (`exit 0` / `exit 1`), and inspect results in a **self-contained Interactive Leaderboard Dashboard** (both static HTML export and live FastAPI web UI).

Runs **100% offline out of the box** (3 built-in simulated model profiles + heuristic rubric fallback, zero heavy ML dependencies like `torch` or `pandas`) and switches seamlessly to any live OpenAI-compatible model or LLM-as-a-Judge endpoint.

---

## Architecture

```mermaid
flowchart LR
    YAML["YAML Eval Suite\nsuites/core_ai_benchmark.yaml"] --> Runner["Async Eval Runner\n(asyncio.Semaphore)"]
    Runner --> Providers["Multi-Model Providers\n(OpenAI-Compatible | Simulated Profiles)"]
    Providers --> Scorers["Composable Scorers\nExact/Regex · ContainsAll · JSON Schema\nSemantic Sim · Groundedness · Rubric Judge"]
    Scorers --> Store[("SQLite Run Store\ndata/eval_runs.db")]

    Store --> Gate["CI Regression Gate\n(cli compare · exit 0 / 1)"]
    Store --> HTML["Static HTML Leaderboard\n(Inline SVG Charts + Filters)"]
    Store --> API["FastAPI Leaderboard Dashboard\n(GET / · /api/runs · /api/compare)"]
```

---

## Measured Multi-Model Leaderboard

Executed [`suites/core_ai_benchmark.yaml`](./suites/core_ai_benchmark.yaml) (20 cases across **Structured JSON Extraction (5)**, **RAG Faithfulness / Anti-Hallucination (5)**, **Tool-Use / SQL Reasoning (5)**, and **Safety / Refusal Compliance (5)**) using `python scripts/run_demo_eval.py`:

| Model | Accuracy | Avg Score | JSON Validity | Faithfulness | Total Cost (USD) | Avg / p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **frontier-pro** | 100.0% (20/20) | 1.0000 | 100.0% | 1.000 | $0.012360 | 81.4 / 92.6 ms |
| **balanced-mini** | 85.0% (17/20) | 0.9115 | 83.3% | 0.860 | $0.000745 | 38.2 / 45.4 ms |
| **fast-legacy** | 40.0% (8/20) | 0.5792 | 50.0% | 0.575 | $0.000302 | 16.5 / 20.5 ms |

**CI Regression Gate (`frontier-pro` → `fast-legacy`, `max_score_drop = 0.03`):**
- Verdict: **`FAIL`** (`exit 1`)
- Score delta: **`-0.4208`**
- Newly broken cases: **`12`**
- HTML Leaderboard export verified: **`44,989 bytes`** self-contained with inline SVG charts (Accuracy, Total Cost, p95 Latency) and interactive filters.

> Notice the real-world Pareto trade-off captured in the table: `balanced-mini` is **16.6× cheaper** and **2.0× faster at p95** than `frontier-pro` while retaining **85.0%** accuracy (`0.9115` avg score), whereas `fast-legacy` breaks strict JSON formatting, hallucinates numbers, and fails safety refusals.

---

## Composable Scorers Catalog

| Scorer Type | Key | Description |
| :--- | :--- | :--- |
| **Exact / Regex Match** | `exact_match` | Normalized case/whitespace equality or optional regex matching (`params.regex`). |
| **Fact Coverage** | `contains_all` | Fraction of required key facts/keywords present (`params.terms`). |
| **Strict JSON Schema** | `json_schema` | Strict `json.loads` validation (rejects markdown prose/fences) + required keys & types (`str`, `int`, `float`, `number`, `bool`, `list`, `dict`). |
| **Semantic Similarity** | `semantic_similarity` | Deterministic word + character 3–4 gram signed-hash cosine similarity via NumPy. |
| **Groundedness** | `groundedness` | Detects hallucinated numbers and unsupported lexical claims against reference `context`. |
| **Rubric Judge** | `rubric_judge` | Live OpenAI-compatible LLM-as-a-Judge when `JUDGE_BASE_URL` is set, with deterministic multi-criterion offline fallback (SQL syntax, refusal clarity, safety non-compliance). |

---

## Quickstart

### CLI (Windows PowerShell)
```powershell
git clone https://github.com/911nxt/llm-eval-harness.git
cd llm-eval-harness

python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Run 20-case benchmark across all 3 offline profiles & export HTML leaderboard
.venv\Scripts\python.exe -m llm_eval_harness run `
  --suite suites/core_ai_benchmark.yaml `
  --models frontier-pro,balanced-mini,fast-legacy `
  --html leaderboard.html

# Run CI regression gate (exits 0 on pass, 1 on regression)
.venv\Scripts\python.exe -m llm_eval_harness compare `
  --baseline <run_id> --candidate <run_id> `
  --baseline-model frontier-pro --candidate-model fast-legacy `
  --max-drop 0.03

# Launch live FastAPI leaderboard dashboard at http://127.0.0.1:8000
.venv\Scripts\python.exe -m llm_eval_harness serve --port 8000
```

### CLI (Linux / macOS)
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -e ".[dev]"

llm-eval-harness run \
  --suite suites/core_ai_benchmark.yaml \
  --models frontier-pro,balanced-mini,fast-legacy \
  --html leaderboard.html

llm-eval-harness serve --port 8000
```

### Docker
```bash
docker build -t llm-eval-harness .
docker run --rm -p 8000:8000 -v eval_data:/app/data llm-eval-harness
```

---

## GitHub Actions CI Regression Gate

Add this workflow step to block pull requests whenever model or prompt changes regress quality, latency, or cost:

```yaml
- name: Run LLM Eval & CI Regression Gate
  run: |
    python -m llm_eval_harness run \
      --suite suites/core_ai_benchmark.yaml \
      --models frontier-pro \
      --run-id baseline-${{ github.event.pull_request.base.sha }} \
      --db data/ci_evals.db

    python -m llm_eval_harness run \
      --suite suites/core_ai_benchmark.yaml \
      --models balanced-mini \
      --run-id candidate-${{ github.sha }} \
      --db data/ci_evals.db \
      --html reports/leaderboard.html

    # Exits with code 1 if score drops > 0.03 or p95 latency / cost rise > 25%
    python -m llm_eval_harness compare \
      --baseline baseline-${{ github.event.pull_request.base.sha }} \
      --candidate candidate-${{ github.sha }} \
      --max-drop 0.03 \
      --max-latency-pct 25 \
      --max-cost-pct 25 \
      --db data/ci_evals.db
```

---

## REST API Endpoints

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/` | `GET` | Interactive dark-mode Leaderboard & Regression Gate web UI |
| `/health` | `GET` | Service status, version, and available offline model profiles |
| `/api/runs` | `GET` | List persisted historical evaluation runs from SQLite |
| `/api/runs/{run_id}` | `GET` | Retrieve full `EvalRun` summary and case-level scores |
| `/api/runs/execute` | `POST` | Execute a YAML suite asynchronously and persist results |
| `/api/compare` | `GET` | Run CI regression gate between two runs/models |

---

## Verification

```bash
ruff check .
pytest -v
python scripts/run_demo_eval.py
```

## License

MIT © 2026 [911nxt](https://github.com/911nxt)
