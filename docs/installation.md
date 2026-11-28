# Installation

## Requirements

| Requirement | Notes |
|---|---|
| Python | 3.11, 3.12 or 3.13 |
| Docker | Docker Engine or Docker Desktop |
| Docker Compose | v2 plugin, invoked as `docker compose` |
| NVIDIA driver + Container Toolkit | Required for vLLM, SGLang and GPU Dynamo/Triton |
| NGC access | Dynamo images are on `nvcr.io`; run `docker login nvcr.io` |
| Disk | Model weights and container images can be many gigabytes |

The CLI itself is host-side Python and does not need a GPU. The deterministic
`demo`, unit tests, config validation and rendering work on any laptop.

## Install from a checkout

```bash
cd private-ai-infra/inference-runtime-manager
uv venv
uv pip install -e '.[dev]'
```

Verify:

```bash
uv run inference-runtime version
uv run inference-runtime engines
uv run inference-runtime demo
```

The `uv` binary is not required by the installed package; it is the supported
development environment for this repository. A plain `python -m venv` plus
`pip install -e '.[dev]'` also works.

## Install a built wheel

```bash
uv build
uv pip install dist/inference_runtime_manager-0.1.0-py3-none-any.whl
```

The wheel contains the four templates and the example Triton model repository
under `inference_runtime_manager/templates` and
`inference_runtime_manager/examples`. The `templates` command discovers them
automatically.

## Verify Docker Compose v2

```bash
docker --version
docker compose version
docker info > /dev/null
```

The CLI deliberately does not fall back to the legacy `docker-compose` binary.
If `docker compose version` fails, install the Compose plugin for your Docker
distribution.

## NVIDIA setup

For GPU engines:

```bash
nvidia-smi
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

If the second command fails, fix the NVIDIA Container Toolkit installation
before using the runtime manager. Docker must be configured with the `nvidia`
runtime. The CLI does not modify Docker daemon configuration.

`resources.gpu_device_ids` selects specific GPUs and renders Compose device
reservations plus `NVIDIA_VISIBLE_DEVICES`. Use GPU UUIDs for stable accounting
when possible; numeric indices are accepted.

## NGC login for Dynamo

The Dynamo template uses:

```text
nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1
bitnamilegacy/etcd:3.6.1
nats:2.11.4
```

Authenticate once:

```bash
docker login nvcr.io
```

The CLI never stores or logs the NGC token. `install dynamo --yes` pulls the
vLLM runtime image plus etcd and NATS. `deploy` may let Docker Compose pull a
missing image; `install` is the auditable path.

## State directory

Default state root:

```text
$XDG_STATE_HOME/pai/runtimes
# or
~/.local/state/pai/runtimes
```

Override per command:

```bash
inference-runtime --state-dir /var/lib/pai/runtimes list
```

Or with `RUNTIME_MANAGER_STATE_DIR`. The root is created lazily on the first
write. State is local machine state, not a cluster-wide registry.

Directory permissions are `0700`; registry, generated Compose/YAML and metadata
files are `0600`. Generated Compose files contain environment references rather
than resolved secrets, but `deployment.yaml` is a copy of your input and may
contain literal values if you put them there.

## Model access

- Hugging Face models are downloaded by the engine container, not by this CLI.
  Set `HF_TOKEN` in the host environment and reference it from `spec.env`.
- Gated models require accepting the licence on Hugging Face.
- For reproducible or offline deployments, download with
  `model-artifact-manager` and use `model.source: local` with `model.path`.
- The CLI does not download models.

## Uninstall

```bash
uv pip uninstall inference-runtime-manager
```

This does not remove deployments, containers, images or the state directory.
Clean deployments first with `inference-runtime remove NAME --yes`, then remove
the state root and Docker images manually if desired.

## Platform notes

- **Linux with NVIDIA GPUs**: primary target.
- **macOS**: the CLI, rendering, tests and demo work; NVIDIA GPU containers do
  not. Docker Desktop cannot run the GPU engines.
- **Windows**: not tested. The Python package is portable, but file locking and
  Docker paths should be verified before relying on it. WSL2 with Docker
  Desktop is the closest supported approximation.
- **Rootless Docker**: works if `docker compose` and GPU access are configured;
  binding ports below 1024 may require additional host settings.