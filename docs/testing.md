# Testing

## Default test suite

```bash
uv run pytest -m "not integration and not gpu" -q
```

The default suite requires:

- no Docker daemon,
- no NVIDIA GPU,
- no network,
- no image pulls,
- no model downloads.

It uses:

- `FakeDockerRunner` from
  `src/inference_runtime_manager/infrastructure/fake.py`
- `FakeHttpClient` and `respx` HTTP stubs
- `FakeClock` to make readiness polling instant and deterministic
- `FakePortChecker` and `FakeGpuProbe`
- temporary `FileStateStore` directories
- checked-in template fixtures

The production `demo` command uses the same fake pieces, but in a temp state
directory, so it is safe on a laptop.

## Markers

```python
@pytest.mark.integration  # real Docker daemon
@pytest.mark.gpu          # real NVIDIA GPU + driver
```

Both are excluded by the default command. Run them explicitly:

```bash
uv run pytest -m integration -q
uv run pytest -m gpu -q
```

### Integration prerequisites

- Docker Engine/Desktop running.
- Docker Compose v2 available.
- No image pulls are performed. Integration tests render every template and
  run `docker compose config --quiet` against it, then probe the real Docker
  runner.

If Docker is absent or the daemon is down, tests skip with a clear reason.

### GPU prerequisites

- NVIDIA driver and `nvidia-smi` installed.
- At least one GPU visible to the host.
- No containers or images are required. Tests query `nvidia-smi` and validate
  a GPU template against a real `NvidiaSmiGpuProbe`.

If `nvidia-smi` is missing or reports no GPUs, tests skip.

## Test areas

| File | Coverage |
|---|---|
| `tests/unit/test_config.py` | schema, interpolation, paths, unknown keys, ports, GPU/parallel rules |
| `test_adapter_validation.py` | per-engine quantization, GPU, revision, health, options, secrets |
| `test_rendering.py` | Compose service/command/port/volume/GPU/healthcheck output; deterministic YAML |
| `test_registry.py` | built-ins, lookup, duplicates, plugin entry points, contract tests |
| `test_state_store.py` | locking, atomic writes, corrupt registry, installs, permissions, threaded updates |
| `test_docker_runner.py` | argv construction, probe, ps parsing, restart counts, timeouts, redaction, log streaming |
| `test_http.py` | respx response codes, timeout, connection refused, malformed JSON, auth headers |
| `test_redaction.py` | token/header/URL credential patterns |
| `test_resources.py` | port checks, nvidia-smi CSV parsing, URL/IPv6 helpers |
| `test_application_install.py` | dry-run, confirmation, image sets, pull failures, records |
| `test_application_deploy.py` | rollback, dry-run side-effect freedom, conflicts, GPU require, health timeout |
| `test_application_update.py` | in-place image update, override, dry-run, pull/health rollback, unknown name |
| `test_lifecycle_status_logs.py` | stop/restart/remove, shared-resource refusal, status, log redaction |
| `test_application_validation.py` | GPU warnings/errors, image manifest checks, report JSON |
| `test_ports.py` | recorded/live port conflicts, wildcard overlap, dry-run skip |
| `test_templates.py` | all shipped templates, pinned tags, local Triton repo, render/output |
| `test_cli.py` | all commands, exit codes, JSON output, dry-run, lifecycle, usage errors |
| `test_example_adapter.py` | third-party example adapter and entry point |
| `integration/test_docker.py` | Compose syntax with real daemon, real runner probe |
| `gpu/test_gpu_probe.py` | real nvidia-smi and GPU validation |

## Assertions that matter

- Dry-run commands assert the fake Docker runner has no calls and no state
  files were created.
- Deploy failure tests assert `up` was attempted, `down` was called, the new
  state directory was removed, and the registry stayed empty.
- Update failure tests assert the previous compose/config bytes were restored,
  the previous containers were started again, and the registry image stayed
  unchanged.
- Registry corruption tests assert the bytes on disk are unchanged.
- Adapter contract tests run every built-in against the same interface and
  template schema.
- Compose output is parsed as YAML and, in integration, validated by Docker
  Compose itself.
- Logs and captured stderr are checked for token redaction.

## CI

`.github/workflows/ci.yml` runs on Python 3.11, 3.12 and 3.13:

```bash
uv venv
uv pip install -e '.[dev]'
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
for file in templates/*/*.yaml; do
  uv run inference-runtime render -f "$file" --dry-run > /dev/null
done
uv build
```

The wheel smoke test verifies that templates and the Triton example repository
are present. Docker/GPU tests are not part of CI.

## Deterministic demo

```bash
uv run inference-runtime demo
./examples/demo.sh
make demo
```

`demo` exercises install, deploy, status, health, logs, stop, restart and
remove with fake backends. `examples/demo.sh` also lists engines/templates and
dry-renders every template.

## Local verification recipe

```bash
uv venv
uv pip install -e '.[dev]'
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
uv run inference-runtime templates
uv run inference-runtime render -f templates/vllm/qwen2.5-7b.yaml --dry-run
uv run inference-runtime demo
```

## Adding tests for a new adapter

1. Add a template under `templates/<engine>/`.
2. Run the adapter contract test (it discovers templates by engine directory).
3. Add engine-specific validation and rendering tests.
4. Test a fake Docker command sequence through the lifecycle use cases.
5. Add a plugin entry-point test if the adapter is third-party.
6. Never require a model download or image pull in the default suite.