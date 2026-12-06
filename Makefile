.PHONY: install format lint test run-api all

install:
	uv sync

format:
	uv run ruff format .

lint:
	uv run ruff check .

test:
	uv run pytest --cov=mylib --cov=api --cov=cli --cov-report=term-missing --cov-fail-under=90

run-api:
	uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

all: install format lint test