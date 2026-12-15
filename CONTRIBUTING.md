# Contributing to inference-capacity-planner

Thank you for your interest in contributing to `inference-capacity-planner`.

## Development Setup

```bash
git clone https://github.com/v-hemish/inference-capacity-planner.git
cd inference-capacity-planner
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Code Quality Checks

Before opening a pull request, ensure formatting, linting, and all tests pass locally:

```bash
uv run ruff format --check .
uv run ruff check .
uv run pytest -v
```

## Guidelines

- **Zero external runtime dependencies**: Keep core package code pure Python 3.11+ standard library so the CLI stays lightweight and works completely offline.
- **Verify public specifications**: Any addition to `MODEL_CATALOG` or `GPU_CATALOG` must cite the official Hugging Face `config.json` or vendor datasheet.
- **Explicit units and assumptions**: Keep byte math exact, distinguish binary `GiB` from decimal `GB`, and document any modeling approximation clearly in code and docs.
- **Regression tests**: Include unit or invariant tests for every new feature or bug fix.
- **Signed commits**: Sign off commits (`git commit -s`) and use SSH/GPG commit signing when configured.
