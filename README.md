# inference-runtime-manager

[![CI](https://github.com/oasabdul/Inference-Runtime-Manager/actions/workflows/ci.yml/badge.svg)](https://github.com/oasabdul/Inference-Runtime-Manager/actions/workflows/ci.yml)

A single CLI to install, render, deploy, update, inspect, health-check,
restart, stop, and remove inference runtimes through Docker Compose v2. It does
not implement an inference engine. It orchestrates existing engines with
generated Compose files, typed configuration, validation, durable state, and
consistent lifecycle semantics.

Version `0.1.0`, Python `>=3.11`.

## Overview

`inference-runtime` manages one or more named deployments. Each deployment
selects an engine adapter:

| Engine | Adapter | API | Pinned template version |
|---|---|---|---|
| vLLM | `vllm` | OpenAI-compatible | v0.6.3 |
| SGLang | `sglang` | OpenAI-compatible | v0.3.6 |
| NVIDIA Triton | `triton` | Triton HTTP/gRPC | 24.10 |
| NVIDIA Dynamo | `dynamo` | OpenAI-compatible frontend | v0.6.1 |

The CLI is deliberately host-side. It renders Compose files, runs Docker
operations with explicit timeouts and captured output, and stores machine state
under `$XDG_STATE_HOME/pai/runtimes` (default
`~/.local/state/pai/runtimes`).

## Features

- Four built-in adapters behind a stable `RuntimeAdapter` interface and a
  registry that supports Python entry points (`pai.runtime_adapters`).
- Strict YAML configuration (`apiVersion: pai/v1`, `kind: InferenceDeployment`)
  with unknown-key rejection, `${VAR}` / `${VAR:-default}` interpolation, and
  adapter-specific validation.
- Real Docker Compose v2 rendering with GPU device reservations, port
  publishing, bind mounts, named Hugging Face cache volumes, health checks,
  labels, and deterministic YAML.
- Lifecycle commands with state locking, atomic JSON writes, port and state
  conflict checks, startup readiness polling, rollback on failed deploy, and
  transactional in-place image updates that preserve model caches and volumes.
- Health and model-readiness checks over HTTP with `ok`, `warning`, `error`,
  `unknown` semantics.
- Redacted log streaming with `--tail` and `--follow`.
- Dry-run behavior that performs no Docker calls and writes no state.
- Injectable Docker runner, HTTP client, clock, port checker, and GPU probe;
  unit tests need neither a GPU nor a Docker daemon.
- Deterministic `demo` command using fake backends.

## Architecture

```text
cli/            Typer commands, human/JSON output, exit-code mapping
domain/         Pydantic configuration, validation issues, registry/state models
application/    Install, deploy, update, status, health, logs, stop/restart/remove
adapters/       vLLM, SGLang, Triton, Dynamo + registry + adapter interface
infrastructure/ Subprocess Docker, Compose YAML, state store, httpx, nvidia-smi
ports/          Protocols for Docker, state, HTTP, clock, ports/GPU/templates
```

Adapters never invoke Docker. They validate configuration, return a Compose
plan, and describe health probes. The lifecycle core invokes the injected
`DockerRunner` and never branches on engine names. See
[`docs/adapters.md`](docs/adapters.md) for the interface and a minimal custom
adapter.

## Quick start

```bash
cd inference-runtime-manager
uv venv
uv pip install -e '.[dev]'

uv run inference-runtime engines
uv run inference-runtime templates
uv run inference-runtime validate -f templates/vllm/qwen2.5-7b.yaml
# validate exits 2 on a machine without a GPU: one warning, not a failure.
uv run inference-runtime render -f templates/vllm/qwen2.5-7b.yaml --dry-run
uv run inference-runtime demo
```

A real GPU deployment requires an NVIDIA driver, the NVIDIA Container Toolkit,
Docker Engine/Desktop, and Docker Compose v2:

```bash
uv run inference-runtime install vllm --image vllm/vllm-openai:v0.6.3 --yes
uv run inference-runtime deploy -f templates/vllm/qwen2.5-7b.yaml --yes
uv run inference-runtime update qwen-chat --image vllm/vllm-openai:v0.6.4 --yes
uv run inference-runtime status qwen-chat
uv run inference-runtime health qwen-chat
uv run inference-runtime logs qwen-chat --tail 100
uv run inference-runtime stop qwen-chat --yes
uv run inference-runtime restart qwen-chat --yes
uv run inference-runtime remove qwen-chat --yes
```

`deploy` will start containers and wait for HTTP and model readiness. It does
not pre-pull images; run `install` first where pull auditing is required.
Docker Compose may pull a missing image during `up`.

## Installation

Requirements:

- Python 3.11, 3.12 or 3.13.
- Docker Engine or Docker Desktop with the Compose v2 plugin (`docker compose`).
- For GPU engines: NVIDIA driver and NVIDIA Container Toolkit.
- For Dynamo: NGC access (`docker login nvcr.io`) for
  `nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1`.

From a checkout:

```bash
uv venv
uv pip install -e '.[dev]'
```

From a built wheel:

```bash
uv build
uv pip install dist/inference_runtime_manager-0.1.0-py3-none-any.whl
```

See [`docs/installation.md`](docs/installation.md) for platform notes.

## Configuration

All deployments use the collection YAML contract:

```yaml
apiVersion: pai/v1
kind: InferenceDeployment
metadata:
  name: qwen-chat
spec:
  engine: vllm
  runtime:
    image: vllm/vllm-openai:v0.6.3
    version: "0.6.3"
  model:
    id: Qwen/Qwen2.5-7B-Instruct
    source: huggingface        # huggingface | local | s3
    revision: main
  resources:
    gpu_count: 1
    gpu_device_ids: ["0"]
    tensor_parallel_size: 1
    pipeline_parallel_size: 1
    gpu_memory_utilization: 0.9
    max_model_len: 8192
    max_num_seqs: 64
  serving:
    host: 127.0.0.1
    port: 8000
    served_model_name: qwen-chat
  env:
    HF_TOKEN: ${HF_TOKEN:-}
  health:
    path: /health
    timeout_seconds: 5
    interval_seconds: 10
    startup_timeout_seconds: 300
```

- Unknown keys are rejected at every level.
- `${VAR}` and `${VAR:-default}` are expanded for configuration fields. Values
  in `spec.env` are kept as references and expanded by Docker Compose, so
  resolved secrets are not written to generated Compose state.
- `s3` model sources are validated but rejected by the built-in adapters in
  `0.1.0`; use `model-artifact-manager` and a local path.
- `gpu_device_ids` maps to Compose device reservations and
  `NVIDIA_VISIBLE_DEVICES`.
- `serving.host` is the host bind address; containers listen on `0.0.0.0`.

The full schema and precedence rules are in
[`docs/configuration.md`](docs/configuration.md).

## Usage

```text
inference-runtime list
inference-runtime engines
inference-runtime install ENGINE [--dry-run] [--yes] [--image IMAGE]
inference-runtime deploy -f CONFIG [--dry-run] [--yes] [--name NAME]
inference-runtime update NAME [--image IMAGE] [--dry-run] [--yes]
inference-runtime status [NAME] [--json]
inference-runtime logs NAME [--tail N] [--follow]
inference-runtime restart NAME [--dry-run] [--yes]
inference-runtime stop NAME [--dry-run] [--yes]
inference-runtime remove NAME [--dry-run] [--yes] [--keep-state]
inference-runtime health NAME [--json]
inference-runtime validate -f CONFIG [--json] [--require-gpu] [--check-image]
inference-runtime render -f CONFIG [--output DIR] [--dry-run]
inference-runtime templates [ENGINE] [--json]
inference-runtime version
```

Global option: `--state-dir DIR` (also `RUNTIME_MANAGER_STATE_DIR`).

Exit codes:

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | failed operation, unhealthy deployment, or a safety refusal |
| 2 | validation warning / degraded or unknown health |
| 3 | usage or configuration error |
| 4 | unsupported environment or runtime (missing Docker/GPU, unknown engine) |

`stop`, `restart`, `remove`, and `update` require `--yes` unless `--dry-run` is
used. `install` requires `--yes` to pull. `deploy` is non-destructive and does
not prompt; `--yes` is accepted for automation symmetry.

`deploy --dry-run` validates, checks state/port conflicts, renders, and prints
the Compose document and commands without invoking Docker or writing state.
`install --dry-run` prints pull commands without invoking Docker.
`update --dry-run` loads the saved deployment, renders the replacement Compose
plan, and prints pull/up commands without Docker calls or state writes.

`update NAME` is transactional: it pulls the image, rewrites only the
deployment's Compose plan, starts the service, and waits for health and model
readiness. On failure it restores the previous compose/image and restarts the
previous containers. The deployment name, project, ports, model cache volume,
and generated state directory are preserved.

See [`docs/usage.md`](docs/usage.md) for detailed examples and JSON schemas.

## Integration

`status --json` and `health --json` are the supported machine interfaces for
the gateway, observability and diagnostics repositories. A deployment record
exposes:

```json
{
  "name": "qwen-chat",
  "engine": "vllm",
  "endpoint_url": "http://127.0.0.1:8000",
  "health_url": "http://127.0.0.1:8000/health",
  "metrics_url": "http://127.0.0.1:8000/metrics",
  "model_id": "Qwen/Qwen2.5-7B-Instruct@main",
  "served_model_name": "qwen-chat"
}
```

The gateway can point at `endpoint_url`; Prometheus can scrape `metrics_url`;
the model artifact manager can supply local paths through `source: local`.
Details and composition recipes are in [`docs/integration.md`](docs/integration.md).

## Testing

Default tests require no Docker daemon and no GPU:

```bash
uv run pytest -m "not integration and not gpu" -q
uv run ruff check .
uv run mypy src
```

Integration tests use a real Docker daemon and validate Compose syntax only;
they never pull images. GPU tests query `nvidia-smi` and skip when absent. See
[`docs/testing.md`](docs/testing.md).

The deterministic demo exercises the full lifecycle through fake Docker, HTTP,
clock, port and GPU doubles:

```bash
uv run inference-runtime demo
./examples/demo.sh
```

## Troubleshooting

- `Docker Compose v2 is not available`: install the Compose plugin and verify
  `docker compose version`.
- `permission denied` on the Docker socket: add the user to the `docker` group
  or use a rootless Docker setup; this CLI does not modify Docker permissions.
- Port already in use: change `spec.serving.port` or stop the conflicting
  service. Deploy checks both running sockets and state-recorded reservations.
- Model download stalls: check `HF_TOKEN`, model licence acceptance, and
  container egress. Startup timeout is controlled by
  `spec.health.startup_timeout_seconds`.
- Triton returns 404 for `/v1/models`: expected; Triton is not OpenAI-compatible.
  Use a frontend/gateway translation.
- Corrupt registry: the CLI refuses to mutate it and reports the path. Restore a
  backup or move `registry.json` aside manually.

More in [`docs/troubleshooting.md`](docs/troubleshooting.md) and the
[FAQ](docs/faq.md).

## Security

- Secrets are never required in committed YAML. Use `${VAR}` references and
  `.env` files with restrictive permissions.
- The CLI never logs API keys, tokens, prompts, or completions. Docker log
  output and captured errors are redacted for common token patterns.
- State files are written with `0600` permissions inside `0700` directories.
- The Docker socket is effectively root-equivalent. The CLI assumes a trusted
  operator and does not grant additional privileges.
- Triton and Dynamo examples have no authentication; expose inference only
  behind the authenticated gateway on a trusted network.
- This is software isolation, not physical isolation.

See [`SECURITY.md`](SECURITY.md) and [`docs/security.md`](docs/security.md).

## Known limitations (0.1.0)

See [`docs/roadmap.md`](docs/roadmap.md) for honest near-term work that may
address some of these limitations.

- `update` changes the image only. To change model, ports, resources or other
  configuration, render/validate the new config, remove the deployment and
  deploy it again. Rollback restores the previous compose/image and restarts
  the previous containers, but does not verify their health.
- SGLang v0.3.6 cannot enforce HF revisions or pipeline parallelism; Triton
  parallelism is configured in the model repository, not the CLI.
- Triton is not OpenAI-compatible and requires a gateway/frontend for chat.
- Dynamo is single-node vLLM only (etcd/NATS bundled, `--connector none`);
  distributed/disaggregated modes are explicitly rejected.
- S3 model sources are rejected; use `model-artifact-manager` and `source:
  local`.
- Model fit is never inferred from GPU count. No measured memory profiling.
- Engine endpoints have no authentication by default; use the gateway.
- `deploy` may let Docker Compose pull a missing image; run `install` first for
  an auditable pull. No image signature verification.

## Contributing

Contributions are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`docs/development.md`](docs/development.md), run the unit tests and linter, and
add an adapter contract test for new engines.

## Licence

Apache License 2.0. See [`LICENSE`](LICENSE).

The built-in adapters orchestrate third-party software under its own licence.
NVIDIA Triton and NVIDIA Dynamo images are subject to NVIDIA's terms. vLLM and
SGLang are Apache-2.0 upstream projects.