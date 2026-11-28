"""Shared Compose rendering for single-container adapters."""

from __future__ import annotations

from abc import abstractmethod
from pathlib import Path
from typing import Any

from inference_runtime_manager.adapters.base import (
    RuntimeAdapter,
    as_command_list,
    merge_environment,
)
from inference_runtime_manager.domain.compose import ComposePlan
from inference_runtime_manager.domain.config import InferenceDeployment
from inference_runtime_manager.domain.paths import join_url
from inference_runtime_manager.domain.state import ProbeRecord
from inference_runtime_manager.domain.validation import ValidationIssue

HF_CACHE_VOLUME = "hf-cache"
HF_CACHE_CONTAINER = "/root/.cache/huggingface"
LOCAL_MODEL_CONTAINER = "/models/model"


class SingleContainerAdapter(RuntimeAdapter):
    """Base for engines that run as one Compose service.

    Subclasses only build the container command. Port publishing, GPU
    reservations, mounts, labels, health checks and the Compose envelope are
    shared.
    """

    internal_http_port: int | None = None

    def internal_port(self, deployment: InferenceDeployment) -> int:
        return self.internal_http_port or deployment.spec.serving.port

    def validate_engine(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        return [
            *self.validate_reserved_volumes(deployment),
            *self._validate_dtype(deployment),
        ]

    def probe(self, deployment: InferenceDeployment) -> ProbeRecord:
        return self.default_probe(deployment)

    def build_ports(self, deployment: InferenceDeployment) -> list[str]:
        serving = deployment.spec.serving
        host = serving.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return [f"{host}:{serving.port}:{self.internal_port(deployment)}"]

    def build_volumes(self, deployment: InferenceDeployment) -> tuple[list[str], dict[str, Any]]:
        volumes: list[str] = []
        named: dict[str, Any] = {}
        model = deployment.spec.model
        if model.source == "local":
            volumes.append(f"{self.local_model_host_path(deployment)}:{LOCAL_MODEL_CONTAINER}:ro")
        elif model.source == "huggingface":
            volumes.append(f"{HF_CACHE_VOLUME}:{HF_CACHE_CONTAINER}")
            named[HF_CACHE_VOLUME] = {}
        volumes.extend(self.extra_volume_specs(deployment))
        return volumes, named

    def build_service(self, deployment: InferenceDeployment) -> dict[str, Any]:
        service: dict[str, Any] = {
            "image": self.requested_image(deployment),
            "restart": "unless-stopped",
            "command": as_command_list(self.container_command(deployment)),
            "environment": merge_environment(self.environment(deployment)),
            "ports": self.build_ports(deployment),
            "labels": self.labels(deployment),
            "healthcheck": self.healthcheck(
                deployment, internal_port=self.internal_port(deployment)
            ),
            "shm_size": deployment.spec.runtime.shm_size,
        }
        volumes, _named_volumes = self.build_volumes(deployment)
        if volumes:
            service["volumes"] = volumes
        reservation = self.gpu_reservation(deployment)
        if reservation is not None:
            service["deploy"] = {
                "resources": {
                    "reservations": {
                        "devices": [reservation],
                    }
                }
            }
        return service

    def render_compose(self, deployment: InferenceDeployment, state_dir: Path) -> ComposePlan:
        service = self.build_service(deployment)
        _volumes, named_volumes = self.build_volumes(deployment)
        project = self.project_name(deployment)
        compose: dict[str, Any] = {
            "name": project,
            "services": {"runtime": service},
        }
        if named_volumes:
            compose["volumes"] = named_volumes
        base_url = self.endpoint_url(deployment)
        return ComposePlan(
            project_name=project,
            compose=compose,
            primary_service="runtime",
            service_names=("runtime",),
            images=self.images(deployment),
            endpoint_url=base_url,
            health_url=join_url(base_url, deployment.spec.health.path),
            metrics_url=self.metrics_url(deployment),
        )

    @abstractmethod
    def container_command(self, deployment: InferenceDeployment) -> list[str]:
        """Return the engine command (including interpreter if the image needs it)."""
