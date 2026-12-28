FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EVAL_DB_PATH=/app/data/eval_runs.db

WORKDIR /app

COPY pyproject.toml LICENSE README.md ./
COPY src ./src
COPY suites ./suites

RUN pip install --upgrade pip && pip install .

RUN mkdir -p /app/data

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["python", "-m", "llm_eval_harness", "serve", "--host", "0.0.0.0", "--port", "8000"]
