# Security

## Scope and trust model

`inference-runtime-manager` is a host-side operator CLI. It assumes:

- the operator is trusted;
- the Docker socket is root-equivalent and is not exposed to untrusted users;
- the state directory is local and writable only by the operator;
- inference endpoints are on a trusted network unless protected by a gateway.

This is software orchestration, not a security boundary between tenants. It is
not equivalent to physical or VM isolation.

## Secrets

- Configuration supports `${VAR}` and `${VAR:-default}` interpolation.
- `spec.env` references are deliberately preserved and expanded by Docker
  Compose at deploy time, so resolved tokens are not written into
  `compose.yaml`.
- `deployment.yaml` is a byte copy of the user input. If a literal secret was
  placed in the input, it remains there. Use environment references.
- State files are written with `0600` inside `0700` directories.
- `.env.example` contains names and safe placeholders only. `.env` is ignored.
- `HF_TOKEN`, NGC credentials, API keys and authorization headers are never
  logged by the CLI.

## Logging and redaction

Docker stderr and streamed logs pass through regex redaction for common
patterns:

- Hugging Face tokens (`hf_...`)
- OpenAI-style (`sk-...`), GitHub (`ghp_...`, `github_pat_...`), AWS access key
  IDs
- Bearer/authorization headers
- `token=`, `api_key=`, `secret=`, `password=` key/value forms
- credentials embedded in URLs

Redaction is best effort. Engine logs can contain prompts, completions, model
output or arbitrary request data; the CLI cannot classify all of it. Treat log
access as data access. Do not send unredacted logs to public issue trackers.

## State and locking

- The registry is JSON, validated against Pydantic models on read.
- Writes use a temp file + `fsync` + atomic replace; mutations are serialized
  with a thread lock and `filelock`.
- A corrupt registry raises a clear error and is never auto-repaired.
- Per-deployment directories are created exclusively and removed only on
  rollback or explicit remove.
- Deployment names are constrained to safe lowercase characters to prevent path
  traversal. Runtime paths are resolved and checked against the state root.

## Docker and containers

- All Docker commands use argument vectors (`shell=False`), explicit timeouts,
  captured output and no shell interpolation.
- Docker Compose files are generated from validated fields, not user-supplied
  fragments.
- `runtime.extra_args` is passed verbatim to the engine. This is an explicit
  operator escape hatch; it can disable safeguards or expose functionality.
- Containers are generated with `restart: unless-stopped`, explicit ports and
  non-published internal services for Dynamo's etcd/NATS.
- Upstream images run as their upstream user. This project does not force a
  non-root user where it could break engine functionality; the upstream image
  determines that property.
- Image tags are pinned in templates, but not by digest. For higher assurance,
  supply an image digest in `runtime.image`. The CLI does not pull or verify
  signatures.

## Network exposure

- Default bind is `127.0.0.1`.
- Binding `0.0.0.0`/`::` produces a validation warning; use the gateway.
- vLLM/SGLang/Dynamo frontends have no built-in auth configured by the
  templates (vLLM can be configured with `VLLM_API_KEY` in `spec.env`).
- Triton has no authentication in the shipped profile.
- Dynamo etcd/NATS are internal Compose services, not published. Their
  `ALLOW_NONE_AUTHENTICATION` setting is safe only because they are not exposed.
- The gateway is the supported place for tenant authentication, key validation
  and rate limits.

## Images and upstream software

- Image tags were checked with `docker manifest inspect` during development;
  images were not pulled.
- vLLM v0.6.3, SGLang v0.3.6, Triton 24.10 and Dynamo v0.6.1 are pinned in
  templates. Their own security posture, CVEs and support windows are the
  upstream projects' responsibility.
- NVIDIA NGC access uses your Docker credential store. The CLI does not create
  or read registry credentials.
- Dependency scanning is not performed by the default CI. Add
  `pip-audit`/`uv audit` or your organisation's scanner when required.

## Known security limitations

- The CLI cannot verify that a model licence permits your use.
- Model files and caches may contain sensitive or licensed content; removal
  does not delete model caches.
- `recent_errors` in `status` can include text from engine logs. It is
  redacted but not semantically sanitized.
- No API authentication is provided for the runtime manager HTTP endpoints;
  this CLI has no HTTP server.
- Docker Compose may pull a missing image during `deploy`; use `install` first
  when pull auditing matters.
- `remove --keep-state` leaves generated files and logs on disk.
- Software isolation is not physical isolation.

## Reporting

Do not open a public issue for a vulnerability or leaked credential. Use the
repository's private GitHub security advisory flow:

<https://github.com/oasabdul/inference-runtime-manager/security/advisories/new>

Include the affected version (`inference-runtime version`), a minimal
reproduction that does not contain real secrets, and the impact. Rotate any
credential that may have been exposed.

## Supported versions

Security fixes are targeted at the `0.1.x` line. Pre-release or modified forks
are not supported.