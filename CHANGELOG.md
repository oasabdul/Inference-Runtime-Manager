# Changelog

All notable changes to this project are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `inference-runtime update NAME [--image IMAGE] [--dry-run] [--yes]` for
  transactional in-place runtime image updates. The command loads saved state,
  preserves the deployment name, project, ports, model cache volumes and state
  directory, pulls the new image, restarts the service and waits for health and
  model readiness. Failures restore the previous compose/image and restart the
  previous containers. `--dry-run` performs no Docker calls or state writes.

### Changed

- Invalid runtime image overrides now include the underlying validation reason
  instead of only the rejected value.

### Tests

- Cover `update` refusing to pull or rewrite state when the generated compose
  file is missing.

## [0.1.0] - 2026-11-28

### Added

- `inference-runtime` Typer CLI with `list`, `engines`, `install`, `deploy`,
  `status`, `logs`, `restart`, `stop`, `remove`, `health`, `validate`, `render`,
  `templates`, `version` and a deterministic `demo`.
- Strict `pai/v1` `InferenceDeployment` configuration with Pydantic validation,
  environment interpolation, unknown-key rejection, GPU/parallel/port rules,
  local path checks and engine option validation.
- Runtime adapter interface and plugin registry (`pai.runtime_adapters`) with
  built-in vLLM, SGLang, NVIDIA Triton and NVIDIA Dynamo adapters.
- Docker Compose v2 rendering with GPU reservations, published ports, bind
  mounts, named Hugging Face cache volumes, health checks, labels and
  deterministic YAML.
- Docker lifecycle runner using `subprocess` arguments, timeouts, captured
  output, missing-Docker detection and redacted errors.
- Injectable Docker/HTTP/clock/port/GPU ports with fake implementations used by
  tests and `demo`.
- File state registry with `filelock` + thread locking, atomic JSON writes,
  `0600`/`0700` permissions, corruption errors and install records.
- Deploy preflight for state/port conflicts, readiness polling and rollback on
  Compose/startup failure.
- HTTP health and model-readiness checks with `ok`/`warning`/`error`/`unknown`
  health semantics.
- Redacted log streaming with tail/follow and graceful subprocess termination.
- Stop/restart/remove safety including shared model-cache/port refusal and
  `--keep-state`.
- Tested templates for vLLM v0.6.3, SGLang v0.3.6, Triton 24.10 and Dynamo
  v0.6.1, plus a local CPU Triton Python-backend identity repository.
- Example third-party adapter package and deterministic demo script.
- Unit, Docker integration (no pulls) and GPU test suites with default
  exclusion of hardware tests.
- Documentation for installation, configuration, architecture, usage, adapters,
  integration, troubleshooting, development, testing and security.
- Apache-2.0 licence, Makefile, `.env.example`, `.gitignore`, CI for Python
  3.11/3.12/3.13, wheel template checks and package build.

### Known limitations

- No in-place update/rollback command; use remove + deploy and preserve caches.
- SGLang v0.3.6 has no revision or pipeline-parallel flag; revisions warn and PP
  is rejected.
- Triton requires a local model repository and is not OpenAI-compatible.
- Dynamo supports only the single-node vLLM backend, bundled etcd/NATS and
  `--connector none`; distributed mode is rejected.
- S3 model sources are rejected in 0.1.0; use `model-artifact-manager` + local
  path.
- Model fit is never inferred; no measured memory profiling.
- No built-in authentication for engine endpoints; use the gateway.
- Docker Compose may pull missing images during deploy if `install` was skipped.

[0.1.0]: https://github.com/oasabdul/Inference-Runtime-Manager/releases/tag/v0.1.0