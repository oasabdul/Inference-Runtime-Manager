# Integration guide

The runtime manager is a producer of local inference endpoints and a consumer of
model paths. It has no database and no HTTP server of its own. Integration uses
the CLI, its JSON output, and the generated Compose deployment.

## Runtime → gateway

After a successful deploy, `status --json` exposes:

```json
{
  "name": "qwen-chat",
  "engine": "vllm",
  "endpoint_url": "http://127.0.0.1:8000",
  "health_url": "http://127.0.0.1:8000/health",
  "metrics_url": "http://127.0.0.1:8000/metrics",
  "model_id": "Qwen/Qwen2.5-7B-Instruct@main",
  "served_model_name": "qwen-chat",
  "api_protocol": "openai"
}
```

The `api_protocol` is available in `engines --json` for each adapter. Gateway
mapping:

```yaml
apiVersion: pai/v1
kind: GatewayConfig
metadata:
  name: local
spec:
  server:
    host: 0.0.0.0
    port: 8080
  auth:
    enabled: true
    mode: local
    keys_file: /etc/pai/secrets/gateway_keys.yaml
  models:
    - alias: qwen-chat
      upstream: http://127.0.0.1:8000
      backend: openai
      health_path: /health
      timeout_seconds: 120
```

`server`, not `listen`, is the gateway 0.1.0 schema. For Triton, the upstream
is the Triton HTTP API and requires gateway translation. For Dynamo, the
upstream is its OpenAI-compatible frontend. Do not expose engine ports
publicly; bind to loopback and use the gateway's auth.

## Runtime → observability

| Engine | Metrics URL |
|---|---|
| vLLM | `http://127.0.0.1:<port>/metrics` |
| SGLang | `http://127.0.0.1:<port>/metrics` (`--enable-metrics` always passed) |
| Triton | `http://127.0.0.1:<metrics_port>/metrics` |
| Dynamo | `http://127.0.0.1:<port>/metrics` |

`health --json` and `status --json` are low-frequency integration points; do
not poll them at Prometheus scrape frequency. Scrape engine metrics directly.

Suggested alerts:

- health state `error` for more than two probe intervals;
- model state `not_ready` after startup timeout;
- restart count increasing;
- endpoint connection refused;
- GPU memory pressure from upstream/DCGM metrics, not from this CLI.

## Model artifact manager → runtime manager

Use a local model path to avoid runtime downloads and enforce a pinned artifact:

```yaml
model:
  id: Qwen/Qwen2.5-7B-Instruct
  source: local
  path: /var/lib/pai/models/Qwen/Qwen2.5-7B-Instruct@main
  revision: main
```

The CLI validates that the path exists and is a directory, mounts it read-only
at `/models/model`, and records it as the managed model cache path. The artifact
manager should write its `manifest.json` inside that directory. The runtime
manager does not verify checksums; use the artifact manager's verification step
before deploy.

Sharing one model path between deployments is allowed for deploy, but `remove`
refuses while another deployment references it. This prevents accidental
cache/model removal assumptions.

## Catalogue → runtime manager

A catalogue recipe can be exported as an `InferenceDeployment` YAML. Keep the
runtime alias (`served_model_name`) distinct from the canonical model ID.
Recommended metadata:

- model ID and immutable revision;
- runtime image tag/digest and tested engine version;
- GPU count/TP/PP and measured memory requirement (not inferred);
- benchmark reference ID, if any.

The runtime manager never claims a model fits from catalogue metadata alone.

## Usage metering → gateway

The runtime manager does not emit token usage events. The gateway owns request
accounting and sends events to metering. Use `status --json` for runtime
identity (`engine`, `model_id`, `served_model_name`) when enriching events.

## Diagnostics → runtime manager

Diagnostics can call:

```bash
inference-runtime status --json
inference-runtime health NAME --json
```

Exit codes:

- `0` healthy;
- `1` error/failed operation;
- `2` warning/unknown;
- `3` usage/config;
- `4` unsupported environment/runtime.

`status` returns 0 when it can read state even if unhealthy; inspect the JSON
health block, or call `health`, for a health exit code.

## Deployment kit → runtime manager

The deployment kit can:

- install the Python package and Docker prerequisites;
- invoke `render --output` to produce Compose artifacts for review;
- invoke `deploy` during a single-server profile;
- consume `status --json` for readiness.

The core CLI does not support Kubernetes or Helm. A deployment kit can map the
rendered Compose plan into another orchestrator, but it must preserve GPU
selection, ports, environment references, health probes and model mounts.

## Security service

- The gateway validates API keys and tenant identity.
- Runtime endpoints remain loopback-only behind the gateway.
- Do not put tenant keys in `spec.env`; they are not needed by the inference
  engine.
- `serving.api_key_env` is only for readiness Authorization headers. It is not a
  tenant auth mechanism.
- Dynamo v0.6.1 and the Triton example do not provide auth; placement behind
  the gateway is required.

## Local composition recipes

**Minimal**

```bash
inference-runtime install vllm --image vllm/vllm-openai:v0.6.3 --yes
inference-runtime deploy -f templates/vllm/qwen2.5-7b.yaml
# configure gateway upstream http://127.0.0.1:8000
```

**Observable**

Add a Prometheus scrape of `status --json` metrics URL and engine metrics.

**Measured**

Run `inference-benchmark` against the endpoint, store the runtime version and
GPU model, and attach the result to the catalogue recipe. Distinguish
`measured` from `estimated`.

**Full single-server**

Install Docker/NVIDIA prerequisites, render/deploy vLLM, start gateway,
observability, metering, and security services; expose only the gateway.