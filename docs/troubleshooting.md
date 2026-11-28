# Troubleshooting

Start with these non-destructive commands:

```bash
inference-runtime version
inference-runtime engines
inference-runtime validate -f deployment.yaml
inference-runtime render -f deployment.yaml --dry-run
inference-runtime status --json
docker compose version
docker info
nvidia-smi
```

## Docker

### `Docker CLI is not available` (exit 4)

`docker` is not in `PATH` for the environment running the CLI. Check with
`which docker`, fix `PATH`, and re-run. The CLI does not fall back to
`docker-compose`.

### `Docker daemon is not reachable` (exit 4)

- Start Docker Desktop/Engine.
- Check `docker info`.
- Linux: ensure the user can access `/var/run/docker.sock` or use a rootless
  setup. Adding a user to the `docker` group grants root-equivalent access; do
  not do this casually on shared hosts.

### `Docker Compose v2 is not available`

Install the Compose plugin. Verify:

```bash
docker compose version --short
```

### Compose file validation

To inspect a rendered plan without starting anything:

```bash
inference-runtime render -f templates/vllm/qwen2.5-7b.yaml --output ./render
docker compose -f render/compose.yaml config
```

The generated file contains `${HF_TOKEN:-}` style references; set or unset the
host variable as needed. `docker compose config` expands it locally.

### `docker compose up` fails

The CLI reports the last stderr lines (redacted) and attempts
`docker compose down`. If rollback itself fails, the new state directory is
preserved and its path is printed. Inspect:

```bash
docker compose -f <state>/deployments/<name>/compose.yaml logs
```

Common causes: missing NVIDIA runtime, invalid image, port already bound,
model access, insufficient shared memory.

## Ports

### `host port 127.0.0.1:8000 is already in use`

Choose another `spec.serving.port` or stop the other process:

```bash
lsof -nP -iTCP:8000 -sTCP:LISTEN
```

### `port ... is reserved by deployment ...`

A stopped deployment still reserves its published ports until it is removed.
This prevents accidental double-booking. Inspect `status`/`list` and either
remove the old deployment or change the new port.

Dry-run skips the live socket bind but still checks recorded reservations. A
busy port therefore does not block a dry-run.

## GPU

### `nvidia-smi was not found` (warning)

Validation reports a warning, not a failure, unless `--require-gpu` is used.
Install the driver and make `nvidia-smi` available on the host. Docker
containers do not fix a missing host driver.

### Fewer GPUs than requested

`gpu_count` is compared with measured `nvidia-smi` output. Model memory fit is
not inferred. Reduce `gpu_count`/TP/PP or use a larger host.

### Device IDs do not match

Use numeric indices or NVIDIA UUIDs. The adapter does not support PCI bus IDs
for this check. `nvidia-smi --query-gpu=index,uuid,name --format=csv`.

### Container starts but GPU is unavailable

Test the toolkit independently:

```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Check that `deploy.resources.reservations.devices` is accepted by your Compose
version and Docker runtime.

## Model readiness

### Health is `ok` but model is `not_ready`

- OpenAI-compatible engines: confirm `served_model_name` appears in
  `curl http://127.0.0.1:8000/v1/models`.
- Triton: confirm
  `curl http://127.0.0.1:8000/v2/models/<model>/ready`.
- Dynamo: `/health` can return 200 before a worker registers; `/v1/models`
  remains empty until the worker is ready.
- Startup can legitimately take minutes for large weights. The deploy timeout
  is `spec.health.startup_timeout_seconds`.

### `401`/`403` during readiness

Set `serving.api_key_env` to the host environment variable containing the
token, and configure the engine itself. For vLLM, for example, put
`VLLM_API_KEY` in `spec.env`. For Dynamo v0.6.1, frontend auth is not
configured; use the gateway.

### Gated Hugging Face model

Accept the licence on Hugging Face, then export `HF_TOKEN` before deploy. The
template passes `${HF_TOKEN:-}` into the container; the CLI never writes the
resolved value into Compose state.

### Downloads fail or are slow

Check container egress, proxy settings inside the container, disk space, and
model cache permissions. `httpx` probing disables host proxies, but the engine
container has its own environment.

## Triton

### `GET /v1/models` returns 404

Expected. Triton is not OpenAI-compatible. Use an OpenAI-compatible frontend or
the gateway translation.

### Model is not ready

Check that `<model.path>/<model.id>/config.pbtxt` exists and mounts as
`/models`. Use the local Python identity template to isolate deployment
plumbing from model/backend issues:

```bash
inference-runtime render -f templates/triton/ensemble-example.yaml --dry-run
```

### gRPC/metrics ports

The template publishes 8000/8001/8002. If you do not want gRPC or metrics,
remove `spec.serving.grpc_port`/`metrics_port`; validation reports metrics as
unpublished.

## Dynamo

### NGC authentication

`docker login nvcr.io` with an account that can access the Dynamo collection.
The CLI does not manage registry credentials.

### etcd/NATS or worker failures

Inspect all services:

```bash
docker compose -f <state>/deployments/dynamo-chat/compose.yaml ps
docker compose -f <state>/deployments/dynamo-chat/compose.yaml logs worker
```

The bundled etcd/NATS are not published to the host. Distributed/multi-node
deployments and GPU Operator are not supported by this single-node adapter.

### Frontend is healthy but `/v1/models` is empty

The worker has not registered yet or failed. Check worker logs and GPU
availability. Model readiness polling will cause deploy to roll back after the
startup timeout.

## State

### Corrupt registry

The CLI reports `RegistryCorruptError` and does not modify the file. Restore a
backup or move `registry.json` aside manually. There is no automatic repair.
Do this only after inspecting the file; moving it loses the deployment
inventory, not the containers.

### Orphan state directory

If a deploy is interrupted after creating the directory but before registry
registration, the next deploy refuses to overwrite it. Inspect the Compose file
and containers, clean up manually, then remove the directory. The CLI never
deletes unregistered state automatically.

### Remove refuses because of shared resources

Another deployment references the same managed local model path or port.
Remove the other deployment first, or keep the resource intentionally and
leave this deployment in place. There is no `--force` override.

### `--keep-state`

After `remove --keep-state`, the registry no longer knows the deployment, so
`status`, `logs` and `remove` cannot target it. Files remain for forensics.

## Logs

### Secret appears in output

Redaction covers common token formats and authorization headers, but it is
best effort. Engine logs can contain arbitrary prompts/model output. Do not
route logs to a system with broader access than the data warrants. If you find
a missed pattern, open a security report rather than pasting the secret in a
public issue.

### Follow mode does not exit

`--follow` is intended to stream until Ctrl-C. Ctrl-C exits 130 and terminates
the Docker child process. For a finite dump use `--tail N`.

## Exit codes

- `1`: operation failed, deployment unhealthy, registry/state error, removal
  refusal.
- `2`: validation warning or degraded `health`.
- `3`: configuration/usage error or missing confirmation.
- `4`: unsupported engine/environment (missing Docker/GPU/feature).

Run with `PAI_LOG_LEVEL=debug` for structured Docker command logs. Never include
tokens in bug reports; redact logs before sharing.