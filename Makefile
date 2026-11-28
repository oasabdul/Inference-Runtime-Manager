.PHONY: help install lint format typecheck test test-integration test-gpu test-all \
	validate-templates render-demo demo build clean lock

help:
	@echo "inference-runtime-manager development targets"
	@echo "  make install            Create .venv and install editable package + dev extras"
	@echo "  make lint               Run ruff check"
	@echo "  make format             Format with ruff"
	@echo "  make typecheck          Run mypy on src"
	@echo "  make test               Run unit tests (no Docker daemon or GPU)"
	@echo "  make test-integration   Run Docker integration tests"
	@echo "  make test-gpu           Run GPU tests (skips without nvidia-smi)"
	@echo "  make test-all           Run all tests"
	@echo "  make validate-templates Render every template without Docker"
	@echo "  make demo               Run the deterministic lifecycle demo"
	@echo "  make build              Build sdist and wheel"
	@echo "  make clean              Remove caches and build artifacts"

install:
	uv venv
	uv pip install -e '.[dev]'

lock:
	uv lock

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff format .
	uv run ruff check . --fix

typecheck:
	uv run mypy src

test:
	uv run pytest -m "not integration and not gpu" -q

test-integration:
	uv run pytest -m integration -q

test-gpu:
	uv run pytest -m gpu -q

test-all:
	uv run pytest -q

validate-templates:
	@set -e; for file in templates/*/*.yaml; do \
		echo "rendering $$file"; \
		uv run inference-runtime render -f "$$file" --dry-run > /dev/null; \
	done

demo:
	./examples/demo.sh

build:
	uv build

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info src/*.egg-info .demo-state
	find . -type d -name __pycache__ -prune -exec rm -rf {} +