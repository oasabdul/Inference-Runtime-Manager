# Roadmap

This is a direction document, not a release schedule or a promise. Items move
when they are tested and when the pinned upstream engines support them. There
are no target dates. Priorities are correctness, predictable lifecycle behavior
and hardware-free tests before new engine surface area.

The current released scope and limitations are listed in the
[README](../README.md#known-limitations-010) and [`CHANGELOG.md`](../CHANGELOG.md).
Concrete proposals belong in GitHub issues; this page describes intent.

## Guiding constraints

- Keep engine-specific knowledge inside adapters; no `if engine == ...` in
  application lifecycle code.
- Keep the default test suite free of Docker, GPUs, network and model
  downloads.
- Prefer additive state/JSON changes. A schema break needs a migration and a
  clear error, not silent reinterpretation.
- Do not invent engine flags. Every adapter option must be verified against a
  pinned upstream version.
- Failures must leave state inspectable and, where safe, restore the previous
  deployment.

## Near term (next minor release candidates)

### Configuration-aware updates

`update` currently changes the image only. A next step is a transactional
update that can also change model, resource and serving fields after a
port/GPU/state preflight. It needs a clear diff, preserved cache volumes, and
the same rollback guarantees as image updates. Until that lands, use
`remove` plus `deploy` for configuration changes.

### Verify rollback health

Image-update rollback restores the previous Compose files and restarts the old
containers, but does not wait for health or model readiness. Add a bounded
post-rollback readiness check and report whether the old version actually
recovered. This turns "containers restarted" into a useful recovery signal.

### Adapter conformance tests

Provide a reusable test kit for third-party adapters: validation cases,
deterministic Compose rendering, health-probe shapes, unsupported-feature
errors and no-secret rendering. The goal is to make
[`examples/custom-adapter/`](../examples/custom-adapter/) the easy path and to
catch interface drift before release.

### State migration harness

Schema version 1 is intentionally additive-only. Before any breaking change,
add explicit migration tests, a backup path and a documented refusal mode for
unknown future versions. Do not silently drop fields.

### Better operational diagnostics

- Record rollback outcome and elapsed time as structured operation-log fields.
- Include the deployment name and state path in more lifecycle errors.
- Add a read-only `doctor`-style check for Docker/Compose/GPU/state permissions
  that never mutates a deployment.

## Later / exploratory

### Model-fit preflight

GPU count checks do not estimate whether weights and KV cache fit. A useful
version would accept measured or vendor-provided memory data, show assumptions,
and remain advisory unless explicitly required. Guessing from parameter count
alone is not acceptable.

### S3 and artifact-manager handoff

Built-in adapters reject S3 model sources. A safer integration is a documented
contract for `model-artifact-manager` to materialize a verified local path, not a
second credential/download implementation inside the runtime manager.

### Newer pinned engine versions

Refresh templates only after verifying flags and endpoints against upstream
source and running the adapter tests. This may unlock SGLang revision or
pipeline-parallel support, newer vLLM options, and updated Triton/Dynamo images.
Version bumps are not automatic.

### Distributed Dynamo

The current Dynamo adapter is single-node vLLM with bundled etcd/NATS and
`--connector none`. Multi-node/disaggregated operation needs a different
topology contract, service discovery and much broader testing. Treat it as a
separate design, not a flag toggle.

### Deployment observability

Explore optional Prometheus metrics or a small status exporter that reuses the
existing `status --json`/`health --json` contracts. Authentication and endpoint
exposure remain the gateway's responsibility.

### Packaging and platform polish

Shell completion, a Homebrew formula and a container image for the CLI are
plausible conveniences. None should change the lifecycle contract or add a
daemon requirement.

## Explicit non-goals

- Implementing an inference server or model runtime.
- Acting as an authentication/authorization gateway for engine endpoints.
- Managing Docker installation, NVIDIA drivers or registry credentials.
- Multi-tenant isolation or a hosted control plane.
- Automatically repairing or deleting unregistered state and model files.
- Inferring model memory fit from parameter count without evidence.

## How to contribute

Small, tested changes are welcome. Start with
[`CONTRIBUTING.md`](../CONTRIBUTING.md) and [`docs/development.md`](development.md).
For a roadmap-sized proposal, open an issue describing the problem, the layer it
belongs to, and how it can be tested without Docker or a GPU where possible.
