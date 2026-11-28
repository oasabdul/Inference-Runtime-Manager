"""Stable adapter interface and shared validation helpers.

Adapters contribute three things: configuration validation, a deterministic
Compose plan, and probe metadata used for health/model readiness. Lifecycle
orchestration (pull, up, down, logs) is shared and intentionally not adapter
specific.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar

from inference_runtime_manager.domain.compose import ComposePlan
from inference_runtime_manager.domain.config import InferenceDeployment
from inference_runtime_manager.domain.paths import connect_host, endpoint_url, join_url
from inference_runtime_manager.domain.state import (
    ModelProbeRecord,
    ProbeKind,
    ProbeRecord,
)
from inference_runtime_manager.domain.validation import Severity, ValidationIssue

_SECRET_HINT_RE = re.compile(
    r"(?:hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16})"
)


def error(
    code: str,
    message: str,
    *,
    field: str | None = None,
    hint: str | None = None,
    unsupported: bool = False,
) -> ValidationIssue:
    return ValidationIssue(
        Severity.error, code, message, field=field, hint=hint, unsupported=unsupported
    )


def warning(
    code: str, message: str, *, field: str | None = None, hint: str | None = None
) -> ValidationIssue:
    return ValidationIssue(Severity.warning, code, message, field=field, hint=hint)


def info(code: str, message: str, *, field: str | None = None) -> ValidationIssue:
    return ValidationIssue(Severity.info, code, message, field=field)


def normalize_version(value: str) -> str:
    return value.strip().lstrip("vV")


def image_tag(image: str) -> str | None:
    reference = image.split("@", 1)[0]
    last_slash = reference.rfind("/")
    last_colon = reference.rfind(":")
    if last_colon > last_slash:
        return reference[last_colon + 1 :]
    return None


def version_matches(tag: str, version: str) -> bool:
    normalized_tag = normalize_version(tag)
    normalized_version = normalize_version(version)
    return (
        normalized_tag == normalized_version
        or normalized_tag.startswith(normalized_version + "-")
        or normalized_tag.startswith(normalized_version + ".")
    )


class RuntimeAdapter(ABC):
    name: ClassVar[str]
    display_name: ClassVar[str]
    default_image: ClassVar[str]
    api_protocol: ClassVar[str] = "openai"
    docs_url: ClassVar[str] = ""
    supported_quantizations: ClassVar[frozenset[str]] = frozenset()
    dtype_choices: ClassVar[frozenset[str]] = frozenset()
    supports_pipeline_parallel: ClassVar[bool] = False
    requires_gpu: ClassVar[bool] = True
    supports_s3_model: ClassVar[bool] = False
    supports_external_metrics_port: ClassVar[bool] = False
    supports_grpc_port: ClassVar[bool] = False
    uses_local_model_mount: ClassVar[bool] = True

    @property
    def supported_engines(self) -> tuple[str, ...]:
        return (self.name,)

    # -- Identity and derived values -------------------------------------
    def project_name(self, deployment: InferenceDeployment) -> str:
        return f"pai-{deployment.metadata.name}"

    def served_model_name(self, deployment: InferenceDeployment) -> str:
        return deployment.spec.serving.served_model_name or deployment.metadata.name

    def requested_image(self, deployment: InferenceDeployment) -> str:
        return deployment.spec.runtime.image or self.default_image

    def images(self, deployment: InferenceDeployment) -> tuple[str, ...]:
        return (self.requested_image(deployment),)

    def install_images(self, image: str | None = None) -> tuple[str, ...]:
        return (image or self.default_image,)

    def published_ports(self, deployment: InferenceDeployment) -> list[tuple[str, int]]:
        return [(deployment.spec.serving.host, deployment.spec.serving.port)]

    def local_model_host_path(self, deployment: InferenceDeployment) -> Path | None:
        model = deployment.spec.model
        if model.source != "local" or not model.path:
            return None
        return Path(model.path)

    def model_reference(self, deployment: InferenceDeployment) -> str:
        model = deployment.spec.model
        if model.source == "local":
            return "/models/model"
        return model.id

    def model_cache_path(self, deployment: InferenceDeployment) -> str | None:
        path = self.local_model_host_path(deployment)
        return str(path) if path else None

    def endpoint_url(self, deployment: InferenceDeployment, *, port: int | None = None) -> str:
        serving = deployment.spec.serving
        selected = port if port is not None else serving.port
        return endpoint_url(connect_host(serving.host), selected)

    def metrics_url(self, deployment: InferenceDeployment) -> str | None:
        if self.supports_external_metrics_port and deployment.spec.serving.metrics_port:
            return (
                self.endpoint_url(deployment, port=deployment.spec.serving.metrics_port)
                + "/metrics"
            )
        return self.endpoint_url(deployment) + "/metrics"

    def environment(self, deployment: InferenceDeployment) -> dict[str, str]:
        environment = dict(deployment.spec.env)
        resources = deployment.spec.resources
        if resources.gpu_device_ids and "NVIDIA_VISIBLE_DEVICES" not in environment:
            environment["NVIDIA_VISIBLE_DEVICES"] = ",".join(resources.gpu_device_ids)
        return environment

    def gpu_reservation(self, deployment: InferenceDeployment) -> dict[str, Any] | None:
        resources = deployment.spec.resources
        if resources.gpu_count <= 0:
            return None
        reservation: dict[str, Any] = {"driver": "nvidia"}
        if resources.gpu_device_ids:
            reservation["device_ids"] = list(resources.gpu_device_ids)
        else:
            reservation["count"] = resources.gpu_count
        reservation["capabilities"] = ["gpu"]
        return reservation

    def default_probe(self, deployment: InferenceDeployment) -> ProbeRecord:
        health = deployment.spec.health
        return ProbeRecord(
            health_path=health.path,
            health_expected_status=health.expected_status,
            timeout_seconds=health.timeout_seconds,
            interval_seconds=health.interval_seconds,
            startup_timeout_seconds=health.startup_timeout_seconds,
            metrics_path="/metrics",
            api_key_env=deployment.spec.serving.api_key_env,
            model_probe=ModelProbeRecord(
                kind=ProbeKind.openai_models,
                path="/v1/models",
                expected=self.served_model_name(deployment),
            ),
        )

    # -- Adapter contract -------------------------------------------------
    def validate(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        if deployment.spec.engine not in self.supported_engines:
            issues.append(
                error(
                    "engine_mismatch",
                    f"adapter {self.name} does not support engine {deployment.spec.engine!r}",
                    field="spec.engine",
                    unsupported=True,
                )
            )
        issues.extend(self._validate_image(deployment))
        issues.extend(self._validate_common(deployment))
        issues.extend(self.validate_engine(deployment))
        issues.extend(self._validate_quantization(deployment))
        return issues

    @abstractmethod
    def validate_engine(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        """Engine-specific validation without I/O."""

    @abstractmethod
    def render_compose(self, deployment: InferenceDeployment, state_dir: Path) -> ComposePlan:
        """Return a deterministic Compose v2 document and integration metadata."""

    @abstractmethod
    def probe(self, deployment: InferenceDeployment) -> ProbeRecord:
        """Return the health and model-readiness probes for this engine."""

    # -- Shared validation -------------------------------------------------
    def _validate_image(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        image = self.requested_image(deployment)
        digest_pinned = "@" in image
        tag = image_tag(image)
        version = deployment.spec.runtime.version
        if not digest_pinned and (tag is None or tag.lower() == "latest"):
            issues.append(
                warning(
                    "mutable_image",
                    f"image uses a mutable tag ({tag or 'no tag'}); pin a release tag "
                    "or digest for reproducible deployments",
                    field="spec.runtime.image",
                )
            )
        if (
            version is not None
            and tag is not None
            and not digest_pinned
            and not version_matches(tag, version)
        ):
            issues.append(
                warning(
                    "image_version_mismatch",
                    f"runtime.image tag {tag!r} does not obviously match "
                    f"runtime.version {version!r}",
                    field="spec.runtime.version",
                )
            )
        return issues

    def _validate_common(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        model = deployment.spec.model
        resources = deployment.spec.resources
        serving = deployment.spec.serving

        if model.source == "s3" and not self.supports_s3_model:
            issues.append(
                error(
                    "model_source_unsupported",
                    "S3 model sources are not supported by this adapter in 0.1.0; "
                    "fetch the artifact with model-artifact-manager and use source: local",
                    field="spec.model.source",
                    unsupported=True,
                )
            )
        if self.requires_gpu and resources.gpu_count == 0:
            issues.append(
                error(
                    "gpu_required",
                    f"{self.display_name} requires at least one GPU (gpu_count >= 1)",
                    field="spec.resources.gpu_count",
                    unsupported=True,
                )
            )
        if resources.pipeline_parallel_size > 1 and not self.supports_pipeline_parallel:
            issues.append(
                error(
                    "pipeline_parallel_unsupported",
                    f"{self.display_name} adapter does not expose pipeline parallelism",
                    field="spec.resources.pipeline_parallel_size",
                    unsupported=True,
                )
            )
        needed = resources.tensor_parallel_size * resources.pipeline_parallel_size
        if resources.gpu_count > needed:
            issues.append(
                warning(
                    "gpu_count_exceeds_parallelism",
                    f"gpu_count={resources.gpu_count} exceeds tensor_parallel_size * "
                    f"pipeline_parallel_size={needed}; allocated GPUs may be unused",
                    field="spec.resources.gpu_count",
                )
            )
        if resources.gpu_device_ids and "NVIDIA_VISIBLE_DEVICES" in deployment.spec.env:
            issues.append(
                error(
                    "gpu_selection_conflict",
                    "set either spec.resources.gpu_device_ids or "
                    "spec.env.NVIDIA_VISIBLE_DEVICES, not both",
                    field="spec.env.NVIDIA_VISIBLE_DEVICES",
                )
            )
        if self.supports_external_metrics_port and serving.metrics_port is None:
            issues.append(
                info(
                    "metrics_port_unpublished",
                    "serving.metrics_port is not set; metrics will not be published to the host",
                    field="spec.serving.metrics_port",
                )
            )
        if not self.supports_external_metrics_port and serving.metrics_port is not None:
            issues.append(
                error(
                    "metrics_port_unsupported",
                    f"{self.display_name} serves /metrics on the inference port; "
                    "remove spec.serving.metrics_port",
                    field="spec.serving.metrics_port",
                )
            )
        if not self.supports_grpc_port and serving.grpc_port is not None:
            issues.append(
                error(
                    "grpc_port_unsupported",
                    f"{self.display_name} does not use spec.serving.grpc_port",
                    field="spec.serving.grpc_port",
                )
            )
        if serving.host in {"0.0.0.0", "::"}:
            issues.append(
                warning(
                    "public_bind",
                    "serving.host binds the inference endpoint on all interfaces; "
                    "place it behind the authenticated gateway",
                    field="spec.serving.host",
                )
            )
        for key, value in deployment.spec.env.items():
            if _SECRET_HINT_RE.search(value) and not value.startswith("${"):
                issues.append(
                    warning(
                        "literal_secret_suspected",
                        f"environment value for {key} looks like a literal credential; "
                        "use an environment reference such as ${VAR} in YAML",
                        field=f"spec.env.{key}",
                    )
                )
        if model.trust_remote_code and not self._supports_trust_remote_code():
            issues.append(
                error(
                    "trust_remote_code_unsupported",
                    f"{self.display_name} adapter does not pass trust_remote_code",
                    field="spec.model.trust_remote_code",
                )
            )
        return issues

    def _supports_trust_remote_code(self) -> bool:
        return True

    def _validate_quantization(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        quantization = deployment.spec.model.quantization
        if quantization is None:
            return []
        if not self.supported_quantizations:
            return [
                error(
                    "quantization_unsupported",
                    f"{self.display_name} adapter does not accept model.quantization",
                    field="spec.model.quantization",
                    unsupported=True,
                )
            ]
        if quantization not in self.supported_quantizations:
            allowed = ", ".join(sorted(self.supported_quantizations))
            return [
                error(
                    "quantization_unsupported",
                    f"quantization {quantization!r} is not supported by {self.display_name}; "
                    f"supported labels: {allowed}",
                    field="spec.model.quantization",
                    unsupported=True,
                )
            ]
        return []

    def _validate_dtype(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        dtype = deployment.spec.model.dtype
        if dtype is None:
            return []
        if not self.dtype_choices:
            return [
                error(
                    "dtype_unsupported",
                    f"{self.display_name} adapter does not accept model.dtype",
                    field="spec.model.dtype",
                )
            ]
        if dtype.lower() not in self.dtype_choices:
            allowed = ", ".join(sorted(self.dtype_choices))
            return [
                error(
                    "dtype_unsupported",
                    f"dtype {dtype!r} is not supported; supported labels: {allowed}",
                    field="spec.model.dtype",
                )
            ]
        return []

    def extra_volume_specs(self, deployment: InferenceDeployment) -> list[str]:
        reserved = {"/models", "/models/model"}
        volumes: list[str] = []
        for mount in deployment.spec.volumes:
            if mount.container in reserved:
                continue
            mode = "ro" if mount.read_only else "rw"
            volumes.append(f"{mount.host}:{mount.container}:{mode}")
        return volumes

    def validate_reserved_volumes(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        reserved = {"/models", "/models/model"}
        return [
            error(
                "reserved_volume_path",
                f"volume container path {mount.container!r} is managed by the adapter",
                field="spec.volumes",
            )
            for mount in deployment.spec.volumes
            if mount.container in reserved
        ]

    def labels(self, deployment: InferenceDeployment) -> dict[str, str]:
        return {
            "pai.runtime.managed": "true",
            "pai.runtime.deployment": deployment.metadata.name,
            "pai.runtime.engine": deployment.spec.engine,
            "pai.runtime.version": "0.1.0",
        }

    def healthcheck(
        self,
        deployment: InferenceDeployment,
        *,
        internal_port: int,
        path: str | None = None,
        expected_status: int | None = None,
    ) -> dict[str, object]:
        health = deployment.spec.health
        check_path = path or health.path
        expected = expected_status if expected_status is not None else health.expected_status
        code = (
            "import sys, urllib.request\n"
            f"try:\n"
            f"    r = urllib.request.urlopen('http://127.0.0.1:{internal_port}{check_path}', "
            f"timeout={health.timeout_seconds:g})\n"
            f"except Exception:\n"
            f"    sys.exit(1)\n"
            f"sys.exit(0 if r.getcode() == {expected} else 1)"
        )
        return {
            "test": ["CMD", "python3", "-c", code],
            "interval": f"{max(1, int(health.interval_seconds))}s",
            "timeout": f"{max(1, int(health.timeout_seconds))}s",
            "retries": 3,
            "start_period": f"{max(1, int(health.startup_timeout_seconds))}s",
        }

    @staticmethod
    def service_labels_for(
        adapter: RuntimeAdapter, deployment: InferenceDeployment
    ) -> dict[str, str]:
        return adapter.labels(deployment)

    def probe_url(self, deployment: InferenceDeployment, path: str) -> str:
        return join_url(self.endpoint_url(deployment), path)


def merge_environment(*mappings: dict[str, str]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for mapping in mappings:
        merged.update(mapping)
    return merged


def as_command_list(command: list[str]) -> list[str]:
    for item in command:
        if not isinstance(item, str) or not item:
            raise ValueError("compose command entries must be non-empty strings")
    return command


def require_option(
    options: dict[str, Any],
    allowed: set[str],
    adapter_name: str,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    for key in sorted(set(options) - allowed):
        issues.append(
            error(
                "unknown_engine_option",
                f"unknown engine_options.{key} for adapter {adapter_name}",
                field=f"spec.engine_options.{key}",
            )
        )
    return issues
