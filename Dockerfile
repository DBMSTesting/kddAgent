FROM --platform=linux/amd64 python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

# Install uv package manager
RUN pip install --no-cache-dir uv

# Copy dependency files first for layer caching
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY scripts ./scripts

# Install project dependencies (frozen from lockfile, no dev deps)
RUN uv sync --frozen --no-dev

# Entrypoint: ensure /output and /logs exist, then run with log capture
ENTRYPOINT ["sh", "-c", "mkdir -p /logs /output && uv run --no-sync python scripts/docker_main.py 2>&1 | tee /logs/runtime.log"]
