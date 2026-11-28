# Usage

Global option: `--state-dir DIR` must appear before the subcommand (or set
`RUNTIME_MANAGER_STATE_DIR`).

```text
inference-runtime [--state-dir DIR] [--version] COMMAND [ARGS]
```

```text
inference-runtime list [--json]
inference-runtime engines [--json]
inference-runtime install ENGINE [--dry-run] [--yes] [--image IMAGE]
inference-runtime deploy -f CONFIG [--dry-run] [--yes] [--name NAME] [--require-gpu]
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
inference-runtime demo
```

`-f/--file` falls back to `PAI_CONFIG_FILE`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | success |
| 1 | failed operation, unhealthy deployment, registry error, safety refusal |
| 2 | validation warning / degraded or unknown health |
| 3 | usage/configuration error, confirmation missing, adapter validation error |
| 4 | unknown engine, missing Docker or required GPU, unsupported runtime feature |

## Typical workflow

```bash
uv run inference-runtime install vllm --image vllm/vllm-openai:v0.6.3 --yes
uv run inference-runtime deploy -f templates/vllm/qwen2.5-7b.yaml --yes
uv run inference-runtime update qwen-chat --image vllm/vllm-openai:v0.6.4 --yes
uv run inference-runtime status qwen-chat
uv run inference-runtime health qwen-chat
uv run inference-runtime logs qwen-chat --tail 100 --follow
uv run inference-runtime restart qwen-chat --yes
uv run inference-runtime stop qwen-chat --yes
uv run inference-runtime remove qwen-chat --yes
```

`deploy` is non-destructive: it does not prompt, and `--yes` is accepted for
automation symmetry but has no effect. `install`, `stop`, `restart`, `remove`
and `update` require `--yes` outside dry-run. If a pull/update/removal/stop is
not confirmed, the CLI exits 3 before side effects.

## `install`

Pulls the adapter's image set and records the selection in `installs.json`.
Dynamo pulls the runtime image, etcd and NATS.

```bash
inference-runtime install vllm --image vllm/vllm-openai:v0.6.3 --yes
inference-runtime install dynamo --yes
inference-runtime install vllm --dry-run
```

- Dry-run prints `docker pull ...`, does not require `--yes`, does not call
  Docker and writes no state.
- Pull failure is exit 1 and does not record the install.
- `engines --json` exposes `installed_image`/`installed_at`.

## `deploy`

1. Loads and validates YAML and adapter rules.
2. Checks GPU presence (warning by default; fatal with `--require-gpu`).
3. Rejects existing deployment names/state directories.
4. Renders Compose.
5. Checks recorded port reservations and, outside dry-run, live sockets.
6. Probes Docker, creates state, runs `docker compose up -d --remove-orphans`.
7. Waits for HTTP health and model readiness.
8. On any failure, runs `docker compose down` and removes only newly created
   state.

```bash
inference-runtime deploy -f templates/vllm/qwen2.5-7b.yaml --dry-run
inference-runtime deploy -f templates/vllm/qwen2.5-7b.yaml
inference-runtime deploy -f my.yaml --name my-alias --require-gpu
```

Dry-run prints the YAML and commands from the Compose plan. It does not check
the live socket, call Docker, or write state; it still checks registered port
reservations and deployment names.

## `list`, `status`, `health`

`list` reads only the registry and never contacts Docker.

```bash
inference-runtime list
inference-runtime list --json
inference-runtime status
inference-runtime status qwen-chat --json
inference-runtime health qwen-chat --json
```

`status` reports container state/restart count, health, model readiness,
endpoint, metrics and recent redacted error-like log lines. It returns 0 when
state could be read even if a deployment is unhealthy. `health` returns 1 for
`error`, 2 for `warning`/`unknown`, and 0 for `ok`.

### `status --json`

```json
{
  "schema_version": 1,
  "deployments": [
    {
      "name": "qwen-chat",
      "engine": "vllm",
      "adapter": "vllm",
      "api_protocol": "openai",
      "image": "vllm/vllm-openai:v0.6.3",
      "images": ["vllm/vllm-openai:v0.6.3"],
      "model_id": "Qwen/Qwen2.5-7B-Instruct@main",
      "served_model_name": "qwen-chat",
      "endpoint_url": "http://127.0.0.1:8000",
      "health_url": "http://127.0.0.1:8000/health",
      "metrics_url": "http://127.0.0.1:8000/metrics",
      "host": "127.0.0.1",
      "port": 8000,
      "gpu_count": 1,
      "phase": "running",
      "container_state": "running",
      "containers": [
        {
          "id": "…",
          "name": "pai-qwen-chat-runtime-1",
          "service": "runtime",
          "state": "running",
          "status": "Up 2 minutes (healthy)",
          "health": "healthy",
          "exit_code": 0,
          "restart_count": 0,
          "image": "vllm/vllm-openai:v0.6.3"
        }
      ],
      "restart_count": 0,
      "health": {
        "state": "ok",
        "detail": "all checks passed",
        "checks": [
          {"name": "containers", "state": "ok", "detail": "1 container(s) running"},
          {"name": "health", "state": "ok", "detail": "HTTP 200 (expected 200)"},
          {"name": "model", "state": "ok", "detail": "served model 'qwen-chat' is present"}
        ],
        "model": {"state": "ready", "detail": "served model 'qwen-chat' is present"}
      },
      "model": {"state": "ready", "detail": "served model 'qwen-chat' is present"},
      "recent_errors": [],
      "error": null,
      "created_at": "2026-11-28T12:00:00+00:00",
      "updated_at": "2026-11-28T12:00:00+00:00",
      "compose_file": "deployments/qwen-chat/compose.yaml"
    }
  ]
}
```

`health --json` returns:

```json
{
  "schema_version": 1,
  "name": "qwen-chat",
  "endpoint_url": "http://127.0.0.1:8000",
  "health": { "state": "ok", "checks": [], "model": {"state": "ready", "detail": "…"} },
  "containers": [],
  "error": null
}
```

## `logs`

```bash
inference-runtime logs qwen-chat --tail 200
inference-runtime logs qwen-chat --tail 50 --follow
```

Logs are streamed line by line from `docker compose logs --no-color --tail N`.
Common token patterns are redacted. `--follow` runs until interrupted
(Ctrl-C → exit 130) and terminates the Docker child process. SIGTERM is mapped
to the same graceful interrupt path. Negative `--tail` is rejected.

## `restart`, `stop`, `remove`

```bash
inference-runtime restart qwen-chat --yes
inference-runtime stop qwen-chat --yes
inference-runtime remove qwen-chat --yes
inference-runtime remove qwen-chat --yes --keep-state
inference-runtime remove qwen-chat --dry-run
```

- Stop preserves containers, state, Compose file and model caches.
- Restart waits for readiness and marks the phase `unknown` if it fails.
- Remove refuses if another deployment shares the managed local model path or
  a published host port. It never deletes model files or Docker images.
- `--keep-state` leaves files in the state directory after removing the
  registry entry; `logs`/`status` no longer manage it.
- Dry-run prints `docker compose down` and `rm -rf` preview commands without
  executing them.

## `validate` and `render`

```bash
inference-runtime validate -f deployment.yaml
inference-runtime validate -f deployment.yaml --json
inference-runtime validate -f deployment.yaml --check-image
inference-runtime render -f deployment.yaml --dry-run
inference-runtime render -f deployment.yaml --output ./render
```

- `validate` performs adapter checks always; GPU via `nvidia-smi` when
  `gpu_count > 0`; image existence only with `--check-image`
  (`docker manifest inspect`, never pulls).
- `--require-gpu` turns missing/insufficient GPUs into exit 4.
- `render` validates adapter rules but does not probe GPU or images.
- `render` with no `--output` prints Compose YAML to stdout.
- `render --output DIR` writes `compose.yaml`, `deployment.yaml` and
  `metadata.json` (mode 0600).
- `--dry-run` and `--output` are mutually exclusive.

## `templates`, `engines`, `demo`, `version`

```bash
inference-runtime templates
inference-runtime templates vllm
inference-runtime templates --json
inference-runtime engines --json
inference-runtime demo
inference-runtime version
```

`templates` lists packaged templates and descriptions. `engines` lists adapters
and installed images. `demo` runs the full lifecycle with fake Docker, HTTP,
clock, port and GPU doubles in a temp state directory, so it requires no Docker
daemon or GPU. `version` prints CLI, Python and adapter names.

## `update`

```bash
inference-runtime update qwen-chat --image vllm/vllm-openai:v0.6.4 --yes
inference-runtime update qwen-chat --dry-run
inference-runtime update qwen-chat --image vllm/vllm-openai:v0.6.4 --dry-run
```

`update` loads the deployment saved in the state directory, keeps the existing
name, project, ports, model source/cache volume and state directory, and
renders a replacement Compose plan. `--image` overrides the runtime image for
this update; without it the currently recorded image is reused.

1. Validate the saved configuration and image override against the adapter.
2. Render Compose and check recorded port reservations (the live socket is
   skipped because this deployment already owns its port).
3. Pull every image referenced by the new plan.
4. Write the new Compose/config/metadata and run `docker compose up -d
   --remove-orphans`.
5. Wait for HTTP health and model readiness.
6. Atomically replace the registry record with the new image.

`--dry-run` prints the rendered Compose document and pull/up commands without
calling Docker or writing state. A real update requires `--yes`.

If validation, pull, Compose start, health, readiness, or the final state write
fails, the previous compose/config/metadata are restored, the previous
containers are started again, the registry record is left unchanged, and the
command exits 1 with the original error and rollback status. Rollback restores
the previous files and service but does not re-run readiness checks against the
old version.

Model caches, named Hugging Face volumes, local model paths and Docker images
are never deleted. `update` changes the image only; to change the model, ports,
resources or other configuration, use `remove` plus `deploy` (or edit the
saved state with care). `remove` still refuses while another deployment shares
a port or model path.

## State inspection

```bash
inference-runtime --state-dir /var/lib/pai/runtimes status --json
jq . /var/lib/pai/runtimes/registry.json
```

Generated Compose files contain environment references (`${HF_TOKEN:-}`), not
resolved token values. `deployment.yaml` is a byte copy of the input and should
be treated as sensitive if you embedded literal secrets. Never commit a state
directory to Git.