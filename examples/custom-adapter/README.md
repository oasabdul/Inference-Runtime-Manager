# Example third-party adapter

This directory is a working minimal adapter plugin for
`inference-runtime-manager`. It adds an `echo` engine without changing any core
lifecycle code. It serves a static string with
[`hashicorp/http-echo:1.0.0`](https://github.com/hashicorp/http-echo) and is not
an LLM.

## Install and try it

From the repository root:

```bash
uv pip install -e examples/custom-adapter
uv run inference-runtime engines            # echo appears
uv run inference-runtime render -f examples/custom-adapter/echo.yaml --dry-run
```

The entry point is declared in `pyproject.toml`:

```toml
[project.entry-points."pai.runtime_adapters"]
echo = "pai_echo_adapter:build_adapter"
```

The value can be a factory function or an adapter class. A broken plugin is
reported as a warning and does not prevent the built-in adapters from loading.

## Interface

The adapter subclasses `RuntimeAdapter` and implements:

- `validate_engine` — engine-only checks and `engine_options` validation;
- `render_compose` — a deterministic `ComposePlan` with a port, labels,
  endpoint and probes;
- `probe` — health path and optional model-readiness probe.

The lifecycle core handles Docker commands, state, locking, health polling,
rollback and logs. See `docs/adapters.md` for the full contract.

## Limitations

This example is intentionally not included in the package's default test
matrix as a real deployment. It is tested for import, registry registration and
Compose rendering. The real Docker/GPU tests remain separate and excluded by
default. The HTTP echo image has no model, so `model.id` is a placeholder and
the model-readiness probe is disabled.