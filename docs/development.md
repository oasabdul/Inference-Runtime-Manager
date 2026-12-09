# Development

## Setup

```bash
uv venv
uv pip install -e '.[dev]'
uv pip install pre-commit
uv run pre-commit install   # optional; runs ruff and ruff-format on commit
```

The project supports Python 3.11, 3.12 and 3.13. CI runs all three.

## Common commands

```bash
make lint            # ruff check + format check
make format          # ruff format + safe fixes
make typecheck       # mypy src
make test            # unit tests, no Docker/GPU
make test-integration
make test-gpu
make validate-templates
make demo
make build
```

Raw commands:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
```

## Repository layout

```text
src/inference_runtime_manager/
  cli/            app.py, output.py
  domain/         config.py, validation.py, state.py, compose.py, paths.py, errors.py
  application/    install, deploy, status, health, logs, lifecycle, render, catalog, demo
  adapters/       base.py, simple.py, registry.py, vllm.py, sglang.py, triton.py, dynamo.py
  infrastructure/ docker.py, compose.py, state_store.py, http.py, resources.py, fake.py
  ports/          docker.py, state.py, http.py, clock.py, resources.py
templates/        tested engine YAML
examples/         demo.sh, custom-adapter/, Triton model repository
tests/unit/       deterministic tests
tests/integration real Docker, excluded by default
tests/gpu/        real GPU, excluded by default
docs/             operator and contributor documentation
```

## Conventions

- Python 3.11 syntax; avoid features that require 3.12.
- Ruff line length 100, import sorting, bugbear and simplification checks.
- `mypy src` must pass.
- Keep adapter-specific logic in `adapters/`. Do not add engine branches to
  application use cases.
- Use protocols from `ports/` for external effects. New effects need an
  injectable port and a fake or test double.
- Never log secrets, prompts or completions. Any captured Docker output that
  reaches a user passes through `redact()`.
- State files: JSON, atomic writes, `0600`; registry lock around mutations.
- Docker commands: list argv, `shell=False`, explicit timeouts, captured
  output, no global environment mutation.

## Adding an adapter

1. Subclass `RuntimeAdapter` or `SingleContainerAdapter`.
2. Define `name`, `display_name`, `default_image`, API type, quantization/dtype
   allowlists and capability flags.
3. Validate engine options and reserved volume paths.
4. Render a deterministic `ComposePlan` with labels, ports, GPU reservation,
   health check and endpoint metadata.
5. Return a `ProbeRecord`; use an OpenAI `/v1/models` probe or a Triton
   model-ready path.
6. Declare all images (`images`, `install_images`) and host ports
   (`published_ports`).
7. Add a template and run the adapter contract tests.
8. Document flags and version assumptions in `docs/adapters.md`.
9. Add an entry point if the adapter is out-of-tree:

```toml
[project.entry-points."pai.runtime_adapters"]
myengine = "my_package:build_adapter"
```

Do not add engine-specific conditionals to the lifecycle use cases. The
registry resolves the adapter by engine name; the Compose/driver/state layer is
generic.

### Upstream flag verification

The brief requires real flags. When adding or updating an adapter:

- Read the upstream source at the pinned tag, especially the argument parser.
- Confirm the container entrypoint/CMD so Compose `command` is correct.
- Confirm health and model endpoints from the upstream route table.
- Record the tested version in the template, adapter docstring and docs.
- If a capability is not exposed (SGLang revisions, SGLang PP, Triton
  parallelism), reject or warn rather than silently ignoring it.
- Do not claim a model fits in memory without measured profiling.

## State changes

Update these together:

- `VERSION`
- `pyproject.toml` version
- `CHANGELOG.md`
- `__version__` fallback in `src/inference_runtime_manager/__init__.py`
- tests that compare `VERSION`

The installed package version comes from `importlib.metadata`, so an editable
install reflects the pyproject version.

## Releases

1. Update version and changelog.
2. Run the full verification recipe.
3. Build `uv build`; inspect wheel contents (templates, example repository).
4. Commit; tag `v0.1.0` only when ready. This environment does not create a
   remote or push.
5. Container images (when applicable) follow
   `ghcr.io/oasabdul/inference-runtime-manager:<version>` per collection
   conventions. The CLI itself runs on the host and does not require a
   container image.

## Dependency policy

Runtime dependencies: Typer, Pydantic v2, PyYAML, httpx, filelock.

- Typer is pinned to `>=0.29,<1` because this code targets the current Typer
  API and vendored Click model. Re-test CLI usage exit-code mapping when
  upgrading.
- Pydantic v2 is required for the schema semantics.
- `httpx` is used for health probes; `respx` is test-only.
- `filelock` provides cross-process state locking; a per-root thread lock
  serializes same-process access.
- Dev extras include pytest, pytest-asyncio, respx, ruff, mypy, build and type
  stubs.

## Testing your change

At minimum:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
uv run inference-runtime demo
```

For a new template, run its dry-run render and validate the Composed document:

```bash
uv run inference-runtime render -f templates/<engine>/<file>.yaml --dry-run
docker compose -f <rendered.yaml> config --quiet
```

Do not add network, GPU or Docker requirements to the default suite.