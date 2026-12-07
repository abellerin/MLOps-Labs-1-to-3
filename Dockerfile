# Stage 1: Build virtual environment with uv
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml ./
RUN uv sync --no-dev --no-install-project

COPY mylib ./mylib
COPY api ./api
COPY cli ./cli
COPY templates ./templates
COPY models ./models
RUN uv sync --no-dev

# Stage 2: Minimal runtime image
FROM python:3.13-slim-bookworm AS runtime

WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/mylib /app/mylib
COPY --from=builder /app/api /app/api
COPY --from=builder /app/cli /app/cli
COPY --from=builder /app/templates /app/templates
COPY --from=builder /app/models /app/models

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]