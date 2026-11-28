# Configuration

Configuration is YAML with the collection envelope:

```yaml
apiVersion: pai/v1
kind: InferenceDeployment
metadata:
  name: qwen-chat
spec:
  engine: vllm
  # ...
```

The schema is implemented as frozen Pydantic models in
[`domain/config.py`](../src/inference_runtime_manager/domain/config.py).
Unknown keys are rejected at every level except inside `spec.engine_options`,
where the selected adapter validates the allowed keys. Validation is available
without Docker:

```bash
inference-runtime validate -f deployment.yaml
inference-runtime validate -f deployment.yaml --json
```

## Precedence

- CLI option > environment variable > configuration file > built-in default.
- The config path is `-f/--file` or `PAI_CONFIG_FILE`.
- The state root is `--state-dir` or `RUNTIME_MANAGER_STATE_DIR` or XDG
  defaults.
- Logging uses `PAI_LOG_LEVEL`, `PAI_LOG_FORMAT` and `PAI_SERVICE_NAME`.

`spec.env` values are not interpolated by the CLI. They are kept as
`${VAR}`/`${VAR:-default}` references and expanded by Docker Compose at deploy
time. This prevents resolved secrets from being written into generated Compose
state. Everywhere else in the document, `${VAR}` and `${VAR:-default}` are
expanded from the CLI environment; an unset variable with no default is a
configuration error.

```yaml
runtime:
  image: ${RUNTIME_REGISTRY:-docker.io}/vllm/vllm-openai:v0.6.3
```

A `$$` before a brace is not treated as a reference by the CLI, but Docker
Compose has its own escape rules; avoid unnecessary `$` in configuration.

## Top level

| Field | Required | Rules |
|---|---|---|
| `apiVersion` | yes | literal `pai/v1` |
| `kind` | yes | literal `InferenceDeployment` |
| `metadata.name` | yes | `^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$`, max 63 |
| `spec` | yes | see below |

## `spec`

| Field | Required | Default | Rules |
|---|---|---|---|
| `engine` | yes | — | adapter name (`vllm`, `sglang`, `triton`, `dynamo`, or plugin) |
| `runtime` | no | defaults | image/version/command extras |
| `model` | yes | — | model identity and source |
| `resources` | no | gpu_count 1, TP/PP 1, util 0.9 | GPU and parallel settings |
| `serving` | no | 127.0.0.1:8000 | host bind, port, served alias |
| `env` | no | `{}` | string-to-string container environment |
| `volumes` | no | `[]` | additional bind mounts |
| `health` | no | `/health`, 5s, 10s, 300s | health probe timings |
| `engine_options` | no | `{}` | adapter-specific extension point |

### `spec.runtime`

| Field | Default | Notes |
|---|---|---|
| `image` | adapter default | image reference; digest `@sha256:...` accepted |
| `version` | null | compared against the image tag for a warning |
| `extra_args` | `[]` | appended verbatim to the engine's command |
| `shm_size` | `1gb` | Compose `shm_size`, e.g. `512mb`, `16gb` |

`extra_args` is an escape hatch. It is not validated against the upstream
engine version; do not duplicate flags that the adapter manages. For Dynamo it
is appended to the worker command.

### `spec.model`

| Field | Required | Rules |
|---|---|---|
| `id` | yes | Hugging Face ID, local identifier or Triton model name |
| `source` | no (`huggingface`) | `huggingface`, `local`, `s3` |
| `revision` | no | HF revision; not supported by SGLang v0.3.6 (warning) |
| `path` | conditional | required for `local`; must exist and be a directory |
| `quantization` | no | adapter allowlist; lowercase |
| `trust_remote_code` | no (`false`) | not supported by Triton adapter |
| `dtype` | no | adapter allowlist (`auto`, `half`, `float16`, `bfloat16`, `float`, `float32`) |

`source: local` mounts the directory read-only at `/models/model` (vLLM,
SGLang, Dynamo) or mounts the repository at `/models` (Triton). Relative paths
are resolved against the configuration file directory.

`source: s3` is modelled but rejected by all built-in adapters in `0.1.0`.
Fetch the artifact with `model-artifact-manager`, then use `source: local`.
`source: huggingface` requires `path: null`; model downloads happen inside the
engine container.

### `spec.resources`

| Field | Default | Rules |
|---|---|---|
| `gpu_count` | 1 | 0–128; required to be >= TP×PP when > 0 |
| `gpu_device_ids` | null | list of NVIDIA indices/UUIDs; length must equal gpu_count |
| `tensor_parallel_size` | 1 | 1–128 |
| `pipeline_parallel_size` | 1 | 1–128; unsupported by SGLang/Triton |
| `gpu_memory_utilization` | 0.9 | `0 < value <= 1` |
| `max_model_len` | null | positive integer |
| `max_num_seqs` | null | positive integer |

GPU allocation is rendered as a Compose `deploy.resources.reservations.devices`
entry and `NVIDIA_VISIBLE_DEVICES`. Setting both
`resources.gpu_device_ids` and `env.NVIDIA_VISIBLE_DEVICES` is an error.

GPU count is only compared with `nvidia-smi` output. The CLI never claims a
model fits in GPU memory without a measured memory profile.

### `spec.serving`

| Field | Default | Notes |
|---|---|---|
| `host` | `127.0.0.1` | IP bind address; `0.0.0.0` triggers a public-bind warning |
| `port` | 8000 | host port; container port for vLLM/SGLang |
| `served_model_name` | metadata name | OpenAI model alias; also checked in `/v1/models` |
| `grpc_port` | null | Triton only; publish host port to container 8001 |
| `metrics_port` | null | Triton only; publish host port to container 8002 |
| `api_key_env` | null | environment variable name used for readiness Authorization headers; not logged |

The endpoint used for probes is the configured host, except wildcard binds map
to `127.0.0.1`. Metrics for vLLM/SGLang/Dynamo are on the inference port at
`/metrics`. Triton metrics are on `metrics_port` when published.

`api_key_env` only affects readiness checks. It does not configure engine
authentication. For vLLM, set `VLLM_API_KEY` in `spec.env` to make the server
require a key. For Dynamo v0.6.1 no frontend auth is configured; use the
gateway.

### `spec.env`

- Keys must match `^[A-Za-z_][A-Za-z0-9_]*$`.
- Values must be strings.
- Use references for secrets:

```yaml
env:
  HF_TOKEN: ${HF_TOKEN:-}
  VLLM_LOGGING_LEVEL: INFO
```

A literal value that looks like a Hugging Face/OpenAI/GitHub/AWS token produces
a warning; the value is not echoed in the message.

### `spec.volumes`

```yaml
volumes:
  - host: ./data
    container: /data
    read_only: true
```

- Host paths resolve relative to the config file.
- Paths must exist.
- Container paths must be absolute and unique.
- `/models` and `/models/model` are reserved for adapter-managed mounts.
- Bind mounts are rendered as `host:container:ro|rw`.

### `spec.health`

| Field | Default | Rules |
|---|---|---|
| `path` | `/health` | starts with `/`; Triton must use `/v2/health/ready`; Dynamo must use `/health` |
| `timeout_seconds` | 5 | 0–300 |
| `interval_seconds` | 10 | 0–600 |
| `startup_timeout_seconds` | 300 | 0–7200 |
| `expected_status` | 200 | 100–599 |

Deploy waits for both the health endpoint and model readiness before recording
success. A failure triggers Compose rollback.

### `spec.engine_options`

This is the only intentionally open mapping. Each adapter validates its keys.

Adapters other than Dynamo allow no keys in 0.1.0; use
`runtime.extra_args` for engine flags. Dynamo accepts:

```yaml
engine_options:
  backend: vllm              # only vllm
  connector: none            # only none
  distributed: false         # true is rejected
  namespace: pai             # ^[a-z0-9][a-z0-9-]{0,62}$
  worker_image: nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1
  etcd_image: bitnamilegacy/etcd:3.6.1
  nats_image: nats:2.11.4
  system_port: 9090
  worker_extra_args: ["--enforce-eager"]
  frontend_extra_args: []
```

## Validation rules summary

Rejected:

- unknown keys at every fixed-schema level;
- missing `apiVersion`, `kind`, `metadata.name`, `spec.engine`, `spec.model.id`;
- invalid ports, percentages, negative sizes, duplicate volume paths;
- invalid IPv4/IPv6 bind addresses;
- TP×PP exceeding GPU count, parallel settings with zero GPUs;
- GPU device IDs whose count differs from `gpu_count`;
- local model paths that do not exist or are not directories;
- Hugging Face sources with a `path`;
- non-string environment values and invalid environment names;
- unsupported quantization labels, dtypes and Triton revision/parallel settings;
- Dynamo options outside the allowlist, distributed mode, non-vLLM backend,
  NIXL connector.

Warnings:

- mutable image tags (`latest`/untagged);
- obvious version/tag mismatch;
- `nvidia-smi` absent, fewer GPUs than requested, unverified device IDs;
- GPU count greater than TP×PP (unused allocation);
- binding to `0.0.0.0`;
- literal secret-looking environment values;
- SGLang revision not enforceable;
- unpinned Triton metrics port.

Info:

- model fit is not evaluated without a measured profile;
- Triton metrics not published when `metrics_port` is absent;
- example-plugin notice.

Unknown engines produce exit code 4. Adapter validation errors produce code 3
for ordinary config problems and code 4 when the issue is marked unsupported.
Warnings alone produce exit code 2 for `validate`.

## Generated state

```text
<state-root>/
  registry.json                 # deployments, mode 0600
  installs.json                 # pulled image selections
  registry.lock
  deployments/<name>/
    deployment.yaml             # copy of input YAML
    compose.yaml                # rendered Compose
    metadata.json               # effective record
    logs/operations.jsonl       # redacted lifecycle events
```

The registry is validated on every read. Corruption produces a clear error and
no destructive action. Restore a backup or move the file aside manually.