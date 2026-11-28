"""NVIDIA Dynamo single-node Docker adapter.

Pinned and verified against ai-dynamo/dynamo v0.6.1:

* Combined image: ``nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1``
* Frontend: ``python3 -m dynamo.frontend --http-port 8000``
* vLLM worker: ``python3 -m dynamo.vllm --model ... --connector none``
* Service discovery requires etcd and NATS (JetStream); both are bundled as
  non-published Compose services in this single-node profile.
* Health: ``GET /health`` on the frontend; model listing ``GET /v1/models``
* Worker health (system server): ``GET /health`` on DYN_SYSTEM_PORT (9090)
* Metrics: ``GET /metrics`` on the frontend

Distributed and multi-node Dynamo modes, alternative backends (SGLang,
TensorRT-LLM), disaggregated prefill/decode, KV-aware routing and Kubernetes
GPU Operator integration are deliberately not claimed or configured here.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from inference_runtime_manager.adapters.base import (
    RuntimeAdapter,
    error,
    merge_environment,
    require_option,
    warning,
)
from inference_runtime_manager.adapters.vllm import VLLM_QUANTIZATION_METHODS
from inference_runtime_manager.domain.compose import ComposePlan
from inference_runtime_manager.domain.config import InferenceDeployment
from inference_runtime_manager.domain.paths import join_url
from inference_runtime_manager.domain.state import (
    ModelProbeRecord,
    ProbeKind,
    ProbeRecord,
)
from inference_runtime_manager.domain.validation import ValidationIssue

DYNAMO_IMAGE = "nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1"
ETCD_IMAGE = "bitnamilegacy/etcd:3.6.1"
NATS_IMAGE = "nats:2.11.4"
NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
ALLOWED_OPTIONS = {
    "backend",
    "connector",
    "distributed",
    "etcd_image",
    "frontend_extra_args",
    "namespace",
    "nats_image",
    "system_port",
    "worker_extra_args",
    "worker_image",
}


class DynamoAdapter(RuntimeAdapter):
    name = "dynamo"
    display_name = "NVIDIA Dynamo"
    default_image = DYNAMO_IMAGE
    api_protocol = "openai"
    docs_url = "https://github.com/ai-dynamo/dynamo/tree/v0.6.1"
    supported_quantizations = VLLM_QUANTIZATION_METHODS
    dtype_choices = frozenset({"auto", "half", "float16", "bfloat16", "float", "float32"})
    supports_pipeline_parallel = True
    requires_gpu = True
    uses_local_model_mount = True

    def validate_engine(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        options = deployment.spec.engine_options
        issues = require_option(options, ALLOWED_OPTIONS, self.name)
        backend = options.get("backend", "vllm")
        if not isinstance(backend, str) or backend not in {"vllm"}:
            issues.append(
                error(
                    "dynamo_backend_unsupported",
                    "only the vLLM backend is supported in this release; "
                    "SGLang and TensorRT-LLM workers are not configured",
                    field="spec.engine_options.backend",
                    unsupported=True,
                )
            )
        connector = options.get("connector", "none")
        if connector != "none":
            issues.append(
                error(
                    "dynamo_connector_unsupported",
                    "only --connector none (aggregated, single-node) is supported; "
                    "NIXL/disaggregated serving is not configured",
                    field="spec.engine_options.connector",
                    unsupported=True,
                )
            )
        if options.get("distributed", False):
            issues.append(
                error(
                    "dynamo_distributed_unsupported",
                    "distributed/multi-node Dynamo requires etcd, NATS and GPU Operator "
                    "prerequisites that this single-node Docker profile does not manage",
                    field="spec.engine_options.distributed",
                    unsupported=True,
                )
            )
        namespace = options.get("namespace", "dynamo")
        if not isinstance(namespace, str) or not NAMESPACE_RE.match(namespace):
            issues.append(
                error(
                    "dynamo_namespace_invalid",
                    "namespace must match ^[a-z0-9][a-z0-9-]{0,62}$",
                    field="spec.engine_options.namespace",
                )
            )
        for key in ("worker_image", "etcd_image", "nats_image"):
            value = options.get(key)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                issues.append(
                    error(
                        f"dynamo_{key}_invalid",
                        f"engine_options.{key} must be a non-empty image reference",
                        field=f"spec.engine_options.{key}",
                    )
                )
        for key in ("worker_extra_args", "frontend_extra_args"):
            value = options.get(key, [])
            if not isinstance(value, list) or any(
                not isinstance(item, str) or not item for item in value
            ):
                issues.append(
                    error(
                        f"dynamo_{key}_invalid",
                        f"engine_options.{key} must be a list of non-empty strings",
                        field=f"spec.engine_options.{key}",
                    )
                )
        system_port = options.get("system_port", 9090)
        if not isinstance(system_port, int) or not 1 <= system_port <= 65535:
            issues.append(
                error(
                    "dynamo_system_port_invalid",
                    "engine_options.system_port must be a TCP port (1-65535)",
                    field="spec.engine_options.system_port",
                )
            )
        if deployment.spec.health.path != "/health":
            issues.append(
                error(
                    "dynamo_health_path_invalid",
                    "the Dynamo v0.6.1 frontend exposes GET /health; update spec.health.path",
                    field="spec.health.path",
                )
            )
        if deployment.spec.serving.api_key_env is not None:
            issues.append(
                warning(
                    "dynamo_auth_not_configured",
                    "Dynamo v0.6.1 frontend authentication is not configured by this "
                    "adapter; api_key_env is used only for the readiness probe. "
                    "Expose Dynamo through the authenticated gateway.",
                    field="spec.serving.api_key_env",
                )
            )
        return issues

    def _options(self, deployment: InferenceDeployment) -> dict[str, Any]:
        options = deployment.spec.engine_options
        return {
            "backend": options.get("backend", "vllm"),
            "connector": options.get("connector", "none"),
            "etcd_image": options.get("etcd_image", ETCD_IMAGE),
            "nats_image": options.get("nats_image", NATS_IMAGE),
            "namespace": options.get("namespace", "dynamo"),
            "worker_extra_args": options.get("worker_extra_args", []),
            "frontend_extra_args": options.get("frontend_extra_args", []),
            "system_port": options.get("system_port", 9090),
            "worker_image": options.get("worker_image") or self.requested_image(deployment),
        }

    def images(self, deployment: InferenceDeployment) -> tuple[str, ...]:
        options = self._options(deployment)
        images = [
            self.requested_image(deployment),
            options["worker_image"],
            options["etcd_image"],
            options["nats_image"],
        ]
        deduped: list[str] = []
        for image in images:
            if image not in deduped:
                deduped.append(image)
        return tuple(deduped)

    def install_images(self, image: str | None = None) -> tuple[str, ...]:
        primary = image or self.default_image
        images = [primary, ETCD_IMAGE, NATS_IMAGE]
        deduped: list[str] = []
        for item in images:
            if item not in deduped:
                deduped.append(item)
        return tuple(deduped)

    def published_ports(self, deployment: InferenceDeployment) -> list[tuple[str, int]]:
        return [(deployment.spec.serving.host, deployment.spec.serving.port)]

    def _worker_command(self, deployment: InferenceDeployment) -> list[str]:
        model = deployment.spec.model
        resources = deployment.spec.resources
        options = self._options(deployment)
        command: list[str] = [
            "python3",
            "-m",
            "dynamo.vllm",
            "--model",
            self.model_reference(deployment),
        ]
        if model.revision and model.source == "huggingface":
            command.extend(["--revision", model.revision])
        command.extend(
            [
                "--served-model-name",
                self.served_model_name(deployment),
                "--tensor-parallel-size",
                str(resources.tensor_parallel_size),
                "--pipeline-parallel-size",
                str(resources.pipeline_parallel_size),
                "--gpu-memory-utilization",
                str(resources.gpu_memory_utilization),
                "--connector",
                options["connector"],
            ]
        )
        if resources.max_model_len is not None:
            command.extend(["--max-model-len", str(resources.max_model_len)])
        if resources.max_num_seqs is not None:
            command.extend(["--max-num-seqs", str(resources.max_num_seqs)])
        if model.quantization:
            command.extend(["--quantization", model.quantization])
            if model.quantization == "bitsandbytes":
                command.extend(["--load-format", "bitsandbytes"])
        if model.dtype:
            command.extend(["--dtype", model.dtype])
        if model.trust_remote_code:
            command.append("--trust-remote-code")
        command.extend(deployment.spec.runtime.extra_args)
        command.extend(options["worker_extra_args"])
        return command

    def _frontend_command(self, deployment: InferenceDeployment) -> list[str]:
        options = self._options(deployment)
        command = [
            "python3",
            "-m",
            "dynamo.frontend",
            "--http-port",
            "8000",
        ]
        command.extend(options["frontend_extra_args"])
        return command

    def _common_environment(self, deployment: InferenceDeployment) -> dict[str, str]:
        options = self._options(deployment)
        return merge_environment(
            dict(deployment.spec.env),
            {
                "NATS_SERVER": "nats://nats:4222",
                "ETCD_ENDPOINTS": "http://etcd:2379",
                "DYN_NAMESPACE": options["namespace"],
            },
        )

    def _volumes(self, deployment: InferenceDeployment) -> tuple[list[str], dict[str, Any]]:
        volumes: list[str] = []
        named: dict[str, Any] = {}
        model = deployment.spec.model
        if model.source == "local":
            volumes.append(f"{self.local_model_host_path(deployment)}:/models/model:ro")
        elif model.source == "huggingface":
            volumes.append("hf-cache:/root/.cache/huggingface")
            named["hf-cache"] = {}
        volumes.extend(self.extra_volume_specs(deployment))
        return volumes, named

    def build_services(
        self, deployment: InferenceDeployment
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        options = self._options(deployment)
        serving = deployment.spec.serving
        host = serving.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        labels = self.labels(deployment)
        base_env = self._common_environment(deployment)
        worker_env = merge_environment(
            self.environment(deployment),
            base_env,
            {
                "DYN_SYSTEM_ENABLED": "true",
                "DYN_SYSTEM_PORT": str(options["system_port"]),
            },
        )
        frontend_env = base_env
        volumes, named = self._volumes(deployment)
        services: dict[str, Any] = {
            "etcd": {
                "image": options["etcd_image"],
                "restart": "unless-stopped",
                "environment": {"ALLOW_NONE_AUTHENTICATION": "yes"},
                "labels": dict(labels),
            },
            "nats": {
                "image": options["nats_image"],
                "restart": "unless-stopped",
                "command": ["-js"],
                "labels": dict(labels),
            },
            "frontend": {
                "image": self.requested_image(deployment),
                "restart": "unless-stopped",
                "command": self._frontend_command(deployment),
                "environment": frontend_env,
                "ports": [f"{host}:{serving.port}:8000"],
                "depends_on": {
                    "etcd": {"condition": "service_started"},
                    "nats": {"condition": "service_started"},
                },
                "labels": dict(labels),
                "healthcheck": self.healthcheck(deployment, internal_port=8000),
                "shm_size": deployment.spec.runtime.shm_size,
            },
            "worker": {
                "image": options["worker_image"],
                "restart": "unless-stopped",
                "command": self._worker_command(deployment),
                "environment": worker_env,
                "depends_on": {
                    "etcd": {"condition": "service_started"},
                    "nats": {"condition": "service_started"},
                },
                "labels": dict(labels),
                "healthcheck": self.healthcheck(
                    deployment,
                    internal_port=int(options["system_port"]),
                    path="/health",
                ),
                "shm_size": deployment.spec.runtime.shm_size,
            },
        }
        if volumes:
            services["worker"]["volumes"] = volumes
        reservation = self.gpu_reservation(deployment)
        if reservation is not None:
            services["worker"]["deploy"] = {
                "resources": {"reservations": {"devices": [reservation]}}
            }
        return services, named

    def render_compose(self, deployment: InferenceDeployment, state_dir: Path) -> ComposePlan:
        services, named = self.build_services(deployment)
        project = self.project_name(deployment)
        compose: dict[str, Any] = {"name": project, "services": services}
        if named:
            compose["volumes"] = named
        base_url = self.endpoint_url(deployment)
        return ComposePlan(
            project_name=project,
            compose=compose,
            primary_service="frontend",
            service_names=("etcd", "nats", "frontend", "worker"),
            images=self.images(deployment),
            endpoint_url=base_url,
            health_url=join_url(base_url, "/health"),
            metrics_url=join_url(base_url, "/metrics"),
            notes=(
                "Single-node Dynamo v0.6.1 profile: etcd and NATS are bundled and not "
                "published to the host. Distributed mode, alternative backends and "
                "disaggregated serving are not supported.",
                "The NVIDIA image is pulled from nvcr.io; authenticate with "
                "'docker login nvcr.io' and install the NVIDIA Container Toolkit.",
            ),
        )

    def probe(self, deployment: InferenceDeployment) -> ProbeRecord:
        return ProbeRecord(
            health_path="/health",
            health_expected_status=200,
            timeout_seconds=deployment.spec.health.timeout_seconds,
            interval_seconds=deployment.spec.health.interval_seconds,
            startup_timeout_seconds=deployment.spec.health.startup_timeout_seconds,
            metrics_path="/metrics",
            api_key_env=deployment.spec.serving.api_key_env,
            model_probe=ModelProbeRecord(
                kind=ProbeKind.openai_models,
                path="/v1/models",
                expected=self.served_model_name(deployment),
            ),
        )
