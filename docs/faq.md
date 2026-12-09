# Frequently asked questions

Short answers for common questions about lifecycle operations, adapters and
failure recovery. Detailed procedures live in
[`usage.md`](usage.md), [`adapters.md`](adapters.md) and
[`troubleshooting.md`](troubleshooting.md).

## Scope and requirements

### Is this an inference engine?

No. It is a host-side lifecycle manager. It validates configuration, renders
Docker Compose v2 documents, starts and stops containers, and checks engine
health. vLLM, SGLang, Triton and Dynamo do the inference.

### Do I need a GPU or Docker to try it?

Not for `inference-runtime demo`, `validate`, `render`, `templates`, or the
default test suite. A real `deploy`, `update`, `status` or `health` against a
running runtime needs Docker Compose v2. GPU engines additionally need an NVIDIA
driver and the NVIDIA Container Toolkit.

### Which Python versions are supported?

Python 3.11, 3.12 and 3.13. The package metadata requires `>=3.11`.

## Lifecycle

### What is the difference between `install`, `deploy` and `update`?

- `install` pulls an adapter's image set and records it in `installs.json`.
- `deploy` creates a new named deployment from a configuration file and starts
  it.
- `update` replaces the image of an existing deployment in place while keeping
  its name, project, ports, model cache and state directory.

Deploy does not pre-pull images; run `install` first if you want an auditable
pull step. Otherwise Docker Compose may pull a missing image during startup.

### How do I change the model, ports, resources or other configuration?

Render and validate the new configuration, then `remove` the deployment and
`deploy` it again. `update` changes the image only. This is deliberate: changing
ports or model sources in place would need a wider transaction and new
port-conflict checks.

### Does `stop` free the published host port?

No. The registry keeps the deployment and its port reservation so a second
deployment cannot silently double-book the port. Use `remove` when you are done
with the deployment, or choose a different port for the new one.

### Why do `stop`, `restart`, `remove` and `update` require `--yes`?

They interrupt or replace running workloads. `--dry-run` is available without
confirmation because it performs no Docker calls and writes no state. `deploy`
does not prompt; it is additive and non-destructive.

### What happens when `deploy` fails after containers start?

The CLI attempts `docker compose down`, removes only the state it created, and
prints the failed command and redacted output. If cleanup itself fails, the
state directory is preserved for inspection rather than deleted. See
[`troubleshooting.md`](troubleshooting.md#docker-compose-up-fails).

### What exactly does `update` roll back?

On failure it restores the previous `compose.yaml`, `deployment.yaml`,
`metadata.json` and registry record, then starts the previous containers again.
It does not re-run health and model-readiness checks against the old version.
If the previous containers also fail to start, the error and operation log say
so.

### Can I update an image without pulling it?

No. `update` pulls every image in the new plan before writing state. A pull
failure leaves the deployment unchanged and exits 1. `--dry-run` previews the
pull and Compose commands without calling Docker.

### What does `remove --keep-state` leave behind?

Containers are removed, but files under the deployment state directory remain.
The registry entry is removed, so `status`, `logs` and a later `remove` no
longer know about it. Keep the directory only for forensics or manual recovery.

## Adapters

### How does the CLI choose an adapter?

`spec.engine` selects the adapter, for example `vllm`, `sglang`, `triton` or
`dynamo`. Adapters validate the configuration, render Compose and declare health
probes. Lifecycle code never branches on engine names.

### How do I add a custom adapter?

Implement the `RuntimeAdapter` interface, declare images and probes, and
register the package through the `pai.runtime_adapters` entry point. See
[`examples/custom-adapter/`](../examples/custom-adapter/) and
[`adapters.md`](adapters.md). No core lifecycle change is required.

### Why does Triton return 404 for `/v1/models`?

Triton exposes its own HTTP/gRPC API and is not OpenAI-compatible. The runtime
manager checks `/v2/models/<model>/ready` for Triton. Put an OpenAI-compatible
frontend or the gateway in front if clients expect `/v1/chat/completions`.

### Why are HF revisions and pipeline parallelism rejected for SGLang?

The pinned SGLang `v0.3.6` template has no supported revision flag and no
pipeline-parallel flag. The adapter warns or rejects instead of inventing
unsupported flags. Support can be added once it is verified against a newer
pinned upstream version.

### Why can't I use an S3 model source?

The built-in adapters reject S3 sources in `0.1.0`. Download or materialize the
model with `model-artifact-manager`, then use `source: local` and a local path.
This keeps credentials and download behavior out of the runtime container.

### How do I know an adapter flag is real?

Each built-in template records the tested engine version, and adapter tests
assert the generated flags. `validate` and `render --dry-run` show the result
without Docker. Contributions must verify flags against the pinned upstream
source; see [`CONTRIBUTING.md`](../CONTRIBUTING.md).

## Health and troubleshooting

### What do `ok`, `warning`, `error` and `unknown` mean?

`ok` means every applicable check passed. `warning` is degraded but not
definitely broken, such as a starting healthcheck or a model that is not listed
yet. `error` means a failing healthcheck, unreachable endpoint, stopped
container or 5xx response. `unknown` means the check could not be evaluated,
for example a missing API-key environment variable or an adapter without a
model probe.

### Health is 200 but the model is `not_ready`. Why?

The engine process can answer health before weights are loaded or a worker
registers. For OpenAI-compatible engines, check `served_model_name` in
`/v1/models`; for Triton, check the per-model readiness endpoint. Large models
can need minutes, controlled by `spec.health.startup_timeout_seconds`.

### Why does deploy say my port is reserved by a stopped deployment?

State-recorded reservations survive `stop` on purpose. Remove the old
deployment or change `spec.serving.port`. `lsof -nP -iTCP:<port> -sTCP:LISTEN`
finds non-Docker processes holding the socket.

### The CLI exits 4 and mentions Docker or a GPU. What now?

Exit 4 means the environment is unsupported for this operation: Docker CLI or
daemon missing, Compose v2 unavailable, an unknown engine, or a required GPU
that is not present. Start Docker, install the Compose plugin, check
`nvidia-smi`, or rerun `validate` without `--require-gpu` to treat a GPU
shortage as a warning.

### Can I repair a corrupt registry automatically?

No. The CLI refuses to mutate it and reports the path. Restore a backup or move
`registry.json` aside manually. Moving it loses the deployment inventory, not
the running containers or model files. Inspect the file first.

### Are secrets written to state or logs?

`spec.env` values remain `${VAR}` references and are expanded by Docker Compose,
so resolved secrets are not written into generated Compose state. Docker output
and streamed logs are redacted for common token patterns, but redaction is best
effort and cannot catch arbitrary prompts or model output. Do not put literal
secrets in `deployment.yaml`; it is a byte copy of your input.

## State and operations

### Where is state stored?

`$XDG_STATE_HOME/pai/runtimes`, or `~/.local/state/pai/runtimes` by default.
Override with `--state-dir DIR` before the subcommand or set
`RUNTIME_MANAGER_STATE_DIR`. State files are `0600` inside `0700` directories.

### Can two CLI processes run at once?

Registry reads and writes use a thread lock plus a `filelock` file lock. Long
Docker operations do not hold the registry lock. Do not edit state files while a
lifecycle command is running; if a process is killed, inspect the deployment
directory and containers before retrying.

### Is state compatible across releases?

Registry and state JSON are schema version 1. Additive fields are safe; removing
or renaming fields requires a migration and a clear error. Generated Compose is
not a stable public API, but `status --json` and `health --json` are the
supported integration interfaces. Prefer additive JSON changes.

### How should another service integrate with a deployment?

Read `status --json` or `health --json` and use `endpoint_url`, `health_url`,
`metrics_url`, `api_protocol` and `served_model_name`. Do not scrape generated
Compose files or parse human-readable tables. See
[`integration.md`](integration.md).
