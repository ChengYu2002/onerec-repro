.PHONY: setup test lint

setup:
	uv sync --locked

test:
	uv run --locked pytest

lint:
	uv run --locked ruff check src tests
	uv run --locked ruff format --check src tests
