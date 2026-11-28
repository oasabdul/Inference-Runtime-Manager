# Runtime adapters

Adapters are the only engine-aware part of the system. They validate engine
configuration, return a deterministic Compose plan, and declare health and
model-readiness probes. They never run Docker, write state, or print secrets.

This is a deliberate split from the interface suggested in the brief: lifecycle
operations (`install`, `deploy`, `status`, `logs`, `stop`, `restart`, `remove`)
are implemented once in `application/` against the `DockerRunner` and
`StateStore` ports. Adapters contribute the engine-specific inputs to those
operations. Adding an adapter therefore does not require changing core
lifecycle code.

## Interface

Source: [`src/inference_runtime_manager/adapters/base.py`](../src/inference_runtime_manager/adapters/base.py)

```python
class RuntimeAdapter(ABC):
    name: ClassVar[str]  # stable adapter/engine name
    display_name: ClassVar[str]
    default_image: ClassVar[str]
    api_protocol: ClassVar[str]  # "openai", "triton-http", "http", ...
    docs_url: ClassVar[str]
    supported_quantizations: ClassVar[frozenset[str]]
    dtype_choices: ClassVar[frozenset[str]]
    supports_pipeline_parallel: ClassVar[bool]
    requires_gpu: ClassVar[bool]
    supports_s3_model: ClassVar[bool]
    supports_external_metrics_port: ClassVar[bool]
    supports_grpc_port: ClassVar[bool]

    @property
    def supported_engines(self) -> tuple[str, ...]: ...

    def validate(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        """Common checks + validate_engine + quantization checks."""

    @abstractmethod
    def validate_engine(self, deployment: InferenceDeployment) -> list[ValidationIssue]: ...

    @abstractmethod
    def render_compose(self, deployment: InferenceDeployment, state_dir: Path) -> ComposePlan: ...

    @abstractmethod
    def probe(self, deployment: InferenceDeployment) -> ProbeRecord: ...

    def images(self, deployment: InferenceDeployment) -> tuple[str, ...]: ...
    def install_images(self, image: str | None = None) -> tuple[str, ...]: ...
    def published_ports(self, deployment: InferenceDeployment) -> list[tuple[str, int]]: ...
```

### Responsibilities

| Method | Contract |
|---|---|
| `validate` | Pure checks. No Docker, no network. May stat a local model repository for Triton. Returns structured `error`, `warning`, `info` issues. |
| `validate_engine` | Engine-specific rules; called by `validate`. |
| `render_compose` | Deterministic Compose v2 mapping, endpoint/health/metrics URLs, image set, notes. Must not write files. |
| `probe` | Health path/status/timeout plus an optional OpenAI `/v1/models` or Triton model-ready probe. |
| `images` | All images a rendered deployment needs (Dynamo includes etcd/NATS). |
| `install_images` | Images pulled by `install` without a deployment file. |
| `published_ports` | Host bindings reserved in the registry and checked at deploy. |
| `served_model_name` | OpenAI model alias; defaults to `spec.serving.served_model_name` or `metadata.name`. |
| `model_cache_path` | Managed local model path used to refuse unsafe removal when another deployment shares it. |

### Compose plan

```python
@dataclass(frozen=True)
class ComposePlan:
    project_name: str
    compose: dict[str, Any]
    primary_service: str
    service_names: tuple[str, ...]
    images: tuple[str, ...]
    endpoint_url: str
    health_url: str
    metrics_url: str | None
    notes: tuple[str, ...] = ()
```

The Compose document must have a top-level `name`, a `services` mapping, and
the primary service must exist. Services should carry the
`pai.runtime.*` labels supplied by `RuntimeAdapter.labels`.

## Registering an adapter

The registry loads built-ins and then Python entry points in the group
`pai.runtime_adapters`:

```toml
[project.entry-points."pai.runtime_adapters"]
echo = "pai_echo_adapter:build_adapter"
```

The entry point may return an adapter instance, an adapter class, or a factory
function. A bad plugin is recorded as a warning and skipped; it cannot prevent
the CLI from loading built-in adapters. Engine names must be unique.

A complete, working example is in
[`examples/custom-adapter/`](../examples/custom-adapter/) with a test in
`tests/unit/test_example_adapter.py`. Minimal shape:

```python
from inference_runtime_manager.adapters.simple import SingleContainerAdapter


class MyAdapter(SingleContainerAdapter):
    name = "myengine"
    display_name = "My Engine"
    default_image = "example/myengine:1.2.3"
    requires_gpu = True

    def container_command(self, deployment):
        return ["serve", "--model", self.model_reference(deployment)]

    def validate_engine(self, deployment):
        return super().validate_engine(deployment)
```

`SingleContainerAdapter` handles one-service Compose rendering, HF cache/bind
mounts, GPU reservations, ports, labels, health checks and probe defaults.
Override `probe`, `build_ports` or `render_compose` for multi-service engines.
`DynamoAdapter` is a full multi-service example.

## Built-in adapters

### vLLM (`vllm`)

- Template image: `vllm/vllm-openai:v0.6.3`.
- Verified flags from upstream v0.6.3: `--model`, `--revision`,
  `--tensor-parallel-size`, `--pipeline-parallel-size`, `--max-model-len`,
  `--gpu-memory-utilization`, `--max-num-seqs`, `--quantization`,
  `--served-model-name`, `--host`, `--port`, `--trust-remote-code`, `--dtype`.
- The image entrypoint is
  `python3 -m vllm.entrypoints.openai.api_server`; rendered commands are flags
  only.
- `--load-format bitsandbytes` is added automatically for quantization
  `bitsandbytes` because vLLM v0.6.3 requires the load format to match.
- Health: `GET /health`. Models: `GET /v1/models`. Metrics: `/metrics`.
- Quantization allowlist mirrors `vllm/model_executor/layers/quantization`
  at v0.6.3. Hardware support for a method remains model/driver dependent.
- Default image is `latest`; ship templates with pinned tags/digests.

### SGLang (`sglang`)

- Template image: `lmsysorg/sglang:v0.3.6-cu124`.
- Verified flags from v0.3.6 `ServerArgs`: `--model-path`, `--host`, `--port`,
  `--tp-size`, `--context-length`, `--mem-fraction-static`,
  `--max-running-requests`, `--served-model-name`, `--quantization`,
  `--trust-remote-code`, `--dtype`, `--enable-metrics`.
- The image has no conflicting entrypoint; the command includes
  `python3 -m sglang.launch_server`.
- v0.3.6 has no `--revision` flag. `model.revision` on Hugging Face produces a
  warning and is not passed. Use a local path pinned by the artifact manager
  when exact revisions matter.
- v0.3.6 has no pipeline-parallel flag; `pipeline_parallel_size > 1` is
  rejected.
- Health: `GET /health`. Models: `GET /v1/models`. Metrics: `/metrics` because
  `--enable-metrics` is always passed.
- Quantization allowlist is the v0.3.6 CLI set: `awq`, `awq_marlin`,
  `bitsandbytes`, `fp8`, `gptq`, `gptq_marlin`, `marlin`.

### NVIDIA Triton (`triton`)

- Template image: `nvcr.io/nvidia/tritonserver:24.10-py3`.
- Verified CLI: `tritonserver --model-repository=/models --http-port=8000
  --grpc-port=8001 --metrics-port=8002`.
- Model source must be `local` and point at a Triton model repository; the
  adapter validates that `<repository>/<model.id>` exists. No automatic
  Hugging Face conversion is claimed.
- `tensor_parallel_size`/`pipeline_parallel_size` greater than 1 are rejected:
  Triton model parallelism is declared in `config.pbtxt`, not by this adapter.
- Health: `GET /v2/health/ready`. Model readiness:
  `GET /v2/models/<model>/ready`. Metrics: `/metrics` on the published metrics
  port.
- Triton is not OpenAI-compatible. The template serves a local CPU Python
  identity model to validate the plumbing; chat requires a frontend/gateway
  translation layer.
- Port defaults in the template: HTTP 8000, gRPC 8001, metrics 8002.
  `spec.serving.metrics_port`/`grpc_port` control host publishing.

### NVIDIA Dynamo (`dynamo`)

Pinned to ai-dynamo/dynamo v0.6.1, a version with explicit etcd/NATS
prerequisites that matches the brief's scope.

- Images: `nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1`,
  `bitnamilegacy/etcd:3.6.1`, `nats:2.11.4`.
- Frontend command: `python3 -m dynamo.frontend --http-port 8000`.
- Worker command: `python3 -m dynamo.vllm --model ... --connector none`
  plus vLLM engine flags. `--connector none` selects aggregated single-node
  serving, not NIXL/disaggregated serving.
- Bundled internal services:
  - etcd with `ALLOW_NONE_AUTHENTICATION=yes` (not published)
  - NATS with JetStream (`-js`) (not published)
- Environment: `NATS_SERVER=nats://nats:4222`,
  `ETCD_ENDPOINTS=http://etcd:2379`, `DYN_NAMESPACE=<namespace>`, worker
  `DYN_SYSTEM_ENABLED=true`, `DYN_SYSTEM_PORT=9090`.
- Health: frontend `GET /health`; worker `GET /health` on the system port.
  Models: `GET /v1/models`. Metrics: `/metrics`.
- `engine_options`: `backend` (only `vllm`), `connector` (only `none`),
  `distributed` (must be false), `namespace`, `worker_image`, `etcd_image`,
  `nats_image`, `system_port`, `worker_extra_args`, `frontend_extra_args`.
- Not supported or claimed: multi-node/distributed Dynamo, disaggregated
  prefill/decode, KV-aware routing configuration, SGLang/TensorRT-LLM
  backends, Kubernetes GPU Operator deployment, frontend authentication.
  Expose Dynamo only behind the authenticated gateway.
- NGC authentication (`docker login nvcr.io`) is required to pull the NVIDIA
  image. The template does not configure an NGC key.

## Version assumptions and verification

- Flags were checked against upstream source at the pinned tags, not guessed.
- Image tags were checked with `docker manifest inspect` during development;
  no image layers were pulled. NGC tags require suitable access.
- The default `latest` images for vLLM/SGLang are intentionally mutable and
  produce a validation warning. Templates pin versions.
- GPU/model fit is never asserted. Validation only checks declared GPU count
  against `nvidia-smi` when present and explicitly reports that fit is not
  evaluated without a measured profile.
- Upstream flags can change between versions. When upgrading a pinned image,
  re-verify flags against that release's source and update this document and
  the adapter contract tests.