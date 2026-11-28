"""Minimal third-party adapter example.

Install with ``uv pip install -e examples/custom-adapter``. The entry point
group is ``pai.runtime_adapters``; no core lifecycle changes are required.

This adapter is intentionally small: it serves a static string with
hashicorp/http-echo to demonstrate rendering and probing, not an LLM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from inference_runtime_manager.adapters.base import (
    RuntimeAdapter,
    info,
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


class EchoAdapter(RuntimeAdapter):
    name = "echo"
    display_name = "HTTP Echo (example plugin)"
    default_image = "hashicorp/http-echo:1.0.0"
    api_protocol = "http"
    docs_url = "https://github.com/hashicorp/http-echo"
    supported_quantizations = frozenset()
    dtype_choices = frozenset()
    requires_gpu = False
    uses_local_model_mount = False

    def validate_engine(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        issues = require_option(deployment.spec.engine_options, set(), self.name)
        issues.append(
            info(
                "example_plugin",
                "echo is an example adapter: it serves a static string, not a model",
                field="spec.engine",
            )
        )
        return issues

    def render_compose(self, deployment: InferenceDeployment, state_dir: Path) -> ComposePlan:
        del state_dir
        serving = deployment.spec.serving
        command = [
            "-listen=0.0.0.0:" + str(serving.port),
            "-text=inference-runtime echo adapter",
        ]
        service: dict[str, Any] = {
            "image": self.requested_image(deployment),
            "restart": "unless-stopped",
            "command": command,
            "environment": merge_environment(dict(deployment.spec.env)),
            "ports": [f"{serving.host}:{serving.port}:{serving.port}"],
            "labels": self.labels(deployment),
            "shm_size": deployment.spec.runtime.shm_size,
        }
        project = self.project_name(deployment)
        base_url = self.endpoint_url(deployment)
        return ComposePlan(
            project_name=project,
            compose={"name": project, "services": {"runtime": service}},
            primary_service="runtime",
            service_names=("runtime",),
            images=self.images(deployment),
            endpoint_url=base_url,
            health_url=join_url(base_url, deployment.spec.health.path),
            metrics_url=None,
            notes=("Example plugin adapter; not intended for production inference.",),
        )

    def probe(self, deployment: InferenceDeployment) -> ProbeRecord:
        return ProbeRecord(
            health_path=deployment.spec.health.path,
            health_expected_status=200,
            timeout_seconds=deployment.spec.health.timeout_seconds,
            interval_seconds=deployment.spec.health.interval_seconds,
            startup_timeout_seconds=deployment.spec.health.startup_timeout_seconds,
            metrics_path=None,
            model_probe=ModelProbeRecord(kind=ProbeKind.none),
        )


def build_adapter() -> RuntimeAdapter:
    return EchoAdapter()
