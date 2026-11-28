# Architecture

## Goals

- One lifecycle contract for several inference engines.
- Real Docker Compose orchestration, not a simulation-only scaffold.
- Engine-specific knowledge isolated behind an adapter interface.
- Deterministic tests without Docker, GPUs or network downloads.
- Durable, inspectable local state with safe failure behavior.

## Layers

```text
cli/            Typer commands, output formatting, exit-code mapping
domain/         Pydantic config, validation issues, state/registry models
application/    install, deploy, update, status, health, logs, stop/restart/remove
adapters/       RuntimeAdapter ABC, registry, vLLM/SGLang/Triton/Dynamo
infrastructure/ Docker subprocess, Compose YAML, FileStateStore, httpx, nvidia-smi
ports/          Protocols for Docker, state, HTTP, clock, ports/GPU/templates
```

Dependency direction is inward:

```text
cli -> application -> adapters -> domain
 |          |             |
 +----------+-> ports <---+<- infrastructure implements ports
```

- `domain` does not import `application`, `infrastructure` or `cli`.
- `adapters` import `domain` only.
- `application` imports `domain`, `ports` and adapter registry abstractions.
- `infrastructure` implements `ports` and imports `domain`.
- `cli` wires concrete infrastructure into application use cases.
- No adapter-specific `if engine == ...` branches exist in application or
  lifecycle code.

## Adapter boundary

An adapter provides:

1. validation rules (`validate`, `validate_engine`);
2. a deterministic Compose plan (`render_compose`);
3. probe metadata (`probe`);
4. images and published host ports;
5. naming/model alias conventions.

It does not execute Docker or touch state. See
[`docs/adapters.md`](adapters.md).

## Lifecycle orchestration

### Deploy

```text
load YAML -> interpolate -> Pydantic schema -> adapter validation
  -> GPU check (warning unless --require-gpu)
  -> registry read/state conflict
  -> render Compose
  -> port checks (recorded reservations + live bind unless dry-run)
  -> [dry-run stops here: print plan/commands, no side effects]
  -> Docker probe
  -> create exclusive deployment dir
  -> write deployment.yaml/compose.yaml/metadata.json
  -> docker compose up -d --remove-orphans
  -> poll container + HTTP health + model readiness
  -> add registry entry
  -> success, or compose down + remove only newly created state
```

Rollback never removes pre-existing state: a deploy refuses to start when the
name or deployment directory already exists. If `docker compose down` itself
fails, the new state directory is preserved for operator inspection.

### Update

```text
registry entry -> load saved deployment.yaml + compose.yaml
  -> apply --image or the recorded image
  -> adapter validation
  -> render replacement Compose plan (same state dir, project, ports and volumes)
  -> recorded port checks (skip live bind owned by this deployment)
  -> [dry-run stops here: print plan/pull/up commands, no side effects]
  -> Docker probe
  -> pull every image in the plan
  -> write new deployment.yaml/compose.yaml/metadata.json
  -> docker compose up -d --remove-orphans
  -> poll container + HTTP health + model readiness
  -> replace registry record (preserve created_at/source_config)
  -> failure: restore previous files, compose up the previous plan, keep registry
```

The update is image-focused and reuses the same adapter, Docker runner, state
store, health poller and Compose renderer as deploy. It never branches on
engine names. Rollback restores the previous compose/image and restarts the
previous containers but does not re-run readiness checks against them.

### Status/health

```text
registry -> per deployment:
  docker compose ps --all --format json (+ docker inspect restart counts)
  health endpoint over HTTP
  model readiness over /v1/models or Triton /v2/models/<id>/ready
  last log lines matching error/failed/exception/fatal (redacted)
```

Health states are exactly `ok`, `warning`, `error`, `unknown`. Model states are
`ready`, `not_ready`, `unknown`, `error`. Exit code 1 means an error, 2 means
degraded/unknown, 0 means ok.

### Stop/restart/remove

- `stop`: `docker compose stop`, preserve containers and state.
- `restart`: `docker compose restart` followed by readiness polling.
- `remove`: refuses while another deployment shares a local model path or a
  published host port; then `docker compose down --remove-orphans`, remove the
  registry entry, and optionally remove state.

`--keep-state` removes the registry entry but preserves files. All destructive
commands require `--yes` unless `--dry-run`.

## State and concurrency

- Root: `$XDG_STATE_HOME/pai/runtimes` or `~/.local/state/pai/runtimes`.
- Per-process thread lock + `filelock` file lock around registry reads/writes.
- Atomic writes: temp file in the same directory, `fsync`, `os.replace`, then
  directory `fsync`.
- JSON documents are Pydantic-validated on read; corrupt state raises a clear
  `RegistryCorruptError` and is not repaired automatically.
- Per-deployment directory creation is exclusive; this reserves the name
  without holding the registry lock through a long Docker operation.
- Port reservations are recorded in `registry.json` so a stopped deployment
  still prevents a conflicting deploy until it is removed.

Trust boundary: any local process that can write the state root or access the
Docker socket can influence deployments. State permissions are `0700`/`0600`,
but this is not a multi-tenant security boundary.

## HTTP probing

`ports.http.HttpClient` has one method, one timeout and no retries. The health
poller supplies bounded retry behavior by looping until
`startup_timeout_seconds`. `httpx` is configured with `trust_env=False` so host
proxy settings do not redirect localhost probes. Response bodies are capped at
64 KiB.

Readiness checks never log request or response bodies. Secrets used for
Authorization come from `serving.api_key_env` at check time.

## Logging and redaction

CLI logs are JSON Lines to stderr by default (`PAI_LOG_FORMAT=json`), with
`timestamp`, `level`, `service`, `version`, `message`, and safe context fields.
`text` is available for development. Default level is `warning` so normal
command output stays clean.

Docker stdout/stderr and streamed log lines pass through `redact()`, which
handles Hugging Face, OpenAI-style, GitHub and AWS tokens, Bearer headers,
key/value secrets and URL credentials. Redaction is best effort; it is not a
guarantee that arbitrary user data in engine logs cannot appear.

## Dry-run invariants

`install --dry-run`, `deploy --dry-run`, `update --dry-run`, `stop --dry-run`,
`restart --dry-run` and `remove --dry-run`:

- do not call Docker;
- do not write registry, install or deployment state;
- print the exact Compose/pull commands that would run;
- still load and validate configuration and check recorded state conflicts.

Deploy dry-run intentionally skips the live socket bind check so it is
deterministic on a developer machine with port 8000 occupied. State-recorded
port reservations are still checked.

## Exit codes

| Code | Layer |
|---|---|
| 0 | success |
| 1 | failed Docker operation, unhealthy `health`, health-check error, registry error, removal safety refusal |
| 2 | `validate` warnings, degraded/unknown `health` |
| 3 | usage/configuration error, confirmation required, adapter validation failure |
| 4 | unknown engine, missing Docker/GPU when required, unsupported adapter feature |

`status` is informational and returns 0 when it could read runtime state, even
if a deployment is unhealthy. `health` is the command that returns a health
code.

## Extension points

- Adapter plugins via the `pai.runtime_adapters` entry point group.
- `engine_options` for adapter-specific settings.
- `RuntimeAdapter` composition through `SingleContainerAdapter`.
- Optional adapter notes surfaced during render.
- Template discovery override `PAI_RUNTIME_TEMPLATES_DIR`.

Kubernetes/Helm support is not implemented in the core CLI. A future adapter or
external use case can consume the same domain/plan objects without changing the
Docker Compose lifecycle.