# One image, three roles (chosen by the command): API, UI, ingestion worker.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

# Pre-built index (Qdrant vectors, DuckDB tables, BM25, reranker weights) and eval results.
# Build it first with `make index` (see README); the image then needs no EDGAR or embedding calls to start.
COPY data/index ./data/index
COPY data/raw/manifest.json ./data/raw/manifest.json
COPY eval ./eval

ENV PATH="/app/.venv/bin:$PATH" PORT=8080
EXPOSE 8080
RUN useradd --create-home app && chown -R app /app
USER app

CMD ["sh", "-c", "uvicorn filinglens.api:app --host 0.0.0.0 --port ${PORT}"]
