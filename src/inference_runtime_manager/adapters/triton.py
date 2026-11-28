"""NVIDIA Triton Inference Server adapter.

Verified against the Triton 24.10 release documentation and source:

* Image: ``nvcr.io/nvidia/tritonserver:24.10-py3``
* Typical command: ``tritonserver --model-repository=/models``
* CLI flags: ``--model-repository``, ``--http-port``, ``--grpc-port``,
  ``--metrics-port``
* HTTP health: ``GET /v2/health/ready``
* Model readiness: ``GET /v2/models/<model>/ready``
* Metrics: ``GET /metrics`` on port 8002

Triton exposes its own HTTP/gRPC APIs, not the OpenAI API. Serving chat models
requires an OpenAI-compatible frontend or the private inference gateway's
translation layer. The shipped template uses a local, CPU-loadable Python
backend model to validate the deployment plumbing end to end.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from inference_runtime_manager.adapters.base import (
    RuntimeAdapter,
    as_command_list,
    error,
    merge_environment,
    require_option,
)
from inference_runtime_manager.domain.compose import ComposePlan
from inference_runtime_manager.domain.config import InferenceDeployment
from inference_runtime_manager.domain.paths import join_url
from inference_runtime_manager.domain.state import (
    ModelProbeRecord,
    ProbeKind,
    ProbeRecord,
)
from inference_runtime_manager.domain.validation import ValidationIssue

TRITON_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
TRITON_INTERNAL_HTTP = 8000
TRITON_INTERNAL_GRPC = 8001
TRITON_INTERNAL_METRICS = 8002
TRITON_READY_PATH = "/v2/health/ready"


class TritonAdapter(RuntimeAdapter):
    name = "triton"
    display_name = "NVIDIA Triton"
    default_image = "nvcr.io/nvidia/tritonserver:24.10-py3"
    api_protocol = "triton-http"
    docs_url = (
        "https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html"
    )
    supported_quantizations = frozenset()
    dtype_choices = frozenset()
    supports_pipeline_parallel = False
    requires_gpu = False
    supports_external_metrics_port = True
    supports_grpc_port = True
    uses_local_model_mount = False

    def validate_engine(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        issues.extend(require_option(deployment.spec.engine_options, set(), self.name))
        issues.extend(self._validate_dtype(deployment))
        model = deployment.spec.model
        resources = deployment.spec.resources
        if model.source != "local":
            issues.append(
                error(
                    "triton_model_repository_required",
                    "Triton requires model.source: local pointing at a Triton model "
                    "repository; automatic Hugging Face conversion is not implemented",
                    field="spec.model.source",
                    unsupported=True,
                )
            )
        if not TRITON_MODEL_NAME_RE.match(model.id):
            issues.append(
                error(
                    "triton_model_name_invalid",
                    "Triton model names may contain only letters, digits, '.', '_' and '-'",
                    field="spec.model.id",
                )
            )
        if resources.tensor_parallel_size != 1:
            issues.append(
                error(
                    "triton_tensor_parallel_unsupported",
                    "Triton tensor parallelism is declared in the model's config.pbtxt; "
                    "it is not managed by this adapter",
                    field="spec.resources.tensor_parallel_size",
                )
            )
        if model.revision is not None:
            issues.append(
                error(
                    "triton_revision_unsupported",
                    "Triton loads the repository mounted at model.path; model.revision "
                    "has no meaning for this adapter",
                    field="spec.model.revision",
                )
            )
        if deployment.spec.health.path != TRITON_READY_PATH:
            issues.append(
                error(
                    "triton_health_path_invalid",
                    f"Triton readiness is {TRITON_READY_PATH}; update spec.health.path",
                    field="spec.health.path",
                )
            )
        path = model.path
        if path:
            model_dir = Path(path) / model.id
            if not model_dir.is_dir():
                issues.append(
                    error(
                        "triton_model_missing",
                        f"model directory {model_dir} does not exist inside the model repository",
                        field="spec.model.id",
                    )
                )
        return issues

    def _supports_trust_remote_code(self) -> bool:
        return False

    def build_service(self, deployment: InferenceDeployment) -> dict[str, Any]:
        serving = deployment.spec.serving
        host = serving.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        ports = [f"{host}:{serving.port}:{TRITON_INTERNAL_HTTP}"]
        if serving.grpc_port is not None:
            ports.append(f"{host}:{serving.grpc_port}:{TRITON_INTERNAL_GRPC}")
        if serving.metrics_port is not None:
            ports.append(f"{host}:{serving.metrics_port}:{TRITON_INTERNAL_METRICS}")
        model = deployment.spec.model
        volumes = [f"{model.path}:/models:ro", *self.extra_volume_specs(deployment)]
        service: dict[str, Any] = {
            "image": self.requested_image(deployment),
            "restart": "unless-stopped",
            "command": as_command_list(self.container_command(deployment)),
            "environment": merge_environment(self.environment(deployment)),
            "ports": ports,
            "volumes": volumes,
            "labels": self.labels(deployment),
            "healthcheck": self.healthcheck(
                deployment,
                internal_port=TRITON_INTERNAL_HTTP,
                path=TRITON_READY_PATH,
            ),
            "shm_size": deployment.spec.runtime.shm_size,
        }
        reservation = self.gpu_reservation(deployment)
        if reservation is not None:
            service["deploy"] = {"resources": {"reservations": {"devices": [reservation]}}}
        return service

    def render_compose(self, deployment: InferenceDeployment, state_dir: Path) -> ComposePlan:
        project = self.project_name(deployment)
        base_url = self.endpoint_url(deployment)
        metrics_url = None
        if deployment.spec.serving.metrics_port is not None:
            metrics_url = (
                self.endpoint_url(deployment, port=deployment.spec.serving.metrics_port)
                + "/metrics"
            )
        return ComposePlan(
            project_name=project,
            compose={
                "name": project,
                "services": {"runtime": self.build_service(deployment)},
            },
            primary_service="runtime",
            service_names=("runtime",),
            images=self.images(deployment),
            endpoint_url=base_url,
            health_url=join_url(base_url, TRITON_READY_PATH),
            metrics_url=metrics_url,
            notes=(
                "Triton serves the Triton HTTP/gRPC APIs, not the OpenAI API. "
                "Use an OpenAI-compatible frontend or gateway translation for chat.",
            ),
        )

    def container_command(self, deployment: InferenceDeployment) -> list[str]:
        command = [
            "tritonserver",
            "--model-repository=/models",
            f"--http-port={TRITON_INTERNAL_HTTP}",
            f"--grpc-port={TRITON_INTERNAL_GRPC}",
            f"--metrics-port={TRITON_INTERNAL_METRICS}",
        ]
        command.extend(deployment.spec.runtime.extra_args)
        return command

    def probe(self, deployment: InferenceDeployment) -> ProbeRecord:
        return ProbeRecord(
            health_path=TRITON_READY_PATH,
            health_expected_status=200,
            timeout_seconds=deployment.spec.health.timeout_seconds,
            interval_seconds=deployment.spec.health.interval_seconds,
            startup_timeout_seconds=deployment.spec.health.startup_timeout_seconds,
            metrics_path="/metrics",
            api_key_env=deployment.spec.serving.api_key_env,
            model_probe=ModelProbeRecord(
                kind=ProbeKind.triton_ready,
                path="/v2/models/{model}/ready",
                expected=deployment.spec.model.id,
            ),
        )

    def published_ports(self, deployment: InferenceDeployment) -> list[tuple[str, int]]:
        serving = deployment.spec.serving
        ports = [(serving.host, serving.port)]
        if serving.grpc_port is not None:
            ports.append((serving.host, serving.grpc_port))
        if serving.metrics_port is not None:
            ports.append((serving.host, serving.metrics_port))
        return ports

    def install_images(self, image: str | None = None) -> tuple[str, ...]:
        return (image or self.default_image,)
