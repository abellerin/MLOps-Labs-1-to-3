.PHONY: install install-train format lint test run-api run-gui train docker-build docker-run all

IMAGE_NAME ?= abellerin/mlops-labs-api:latest

install:
	uv sync

install-train:
	UV_CACHE_DIR=/tmp/uv-cache uv sync --group train

format:
	uv run ruff format .

lint:
	uv run ruff check .

test:
	uv run pytest --cov=mylib --cov=api --cov=cli --cov=gui --cov-report=term-missing --cov-fail-under=90

run-api:
	uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

run-gui:
	uv run python -m gui.app

train:
	uv run --group train python -m training.train --n-trials 6 --epochs 5

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run:
	docker run --rm -p 8000:8000 $(IMAGE_NAME)

all: install format lint test