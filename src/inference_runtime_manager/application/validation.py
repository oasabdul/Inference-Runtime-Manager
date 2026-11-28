"""Validation use case: adapter rules plus optional host environment checks."""

from __future__ import annotations

from dataclasses import dataclass

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.application.context import Services
from inference_runtime_manager.domain.config import InferenceDeployment, LoadedDeployment
from inference_runtime_manager.domain.errors import DockerCommandError
from inference_runtime_manager.domain.validation import Severity, ValidationIssue, ValidationReport


@dataclass(frozen=True)
class ValidationOptions:
    require_gpu: bool = False
    check_image: bool = False


@dataclass(frozen=True)
class ValidationOutcome:
    loaded: LoadedDeployment
    adapter: RuntimeAdapter
    report: ValidationReport

    @property
    def deployment(self) -> InferenceDeployment:
        return self.loaded.deployment


def _gpu_issues(
    deployment: InferenceDeployment,
    services: Services,
    *,
    require_gpu: bool,
) -> list[ValidationIssue]:
    resources = deployment.spec.resources
    if resources.gpu_count <= 0:
        return []
    result = services.gpu.probe()
    issues: list[ValidationIssue] = []
    severity = Severity.error if require_gpu else Severity.warning
    if not result.available:
        detail = result.error or "GPU availability is unknown"
        issues.append(
            ValidationIssue(
                severity,
                "gpu_required_missing" if require_gpu else "gpu_unavailable",
                f"{detail}; requested gpu_count={resources.gpu_count}. "
                "Model memory fit is not evaluated.",
                field="spec.resources.gpu_count",
                hint="Run on a host with the NVIDIA driver and nvidia-smi, or lower gpu_count."
                if require_gpu
                else None,
                unsupported=require_gpu,
            )
        )
        return issues
    if result.count < resources.gpu_count:
        issues.append(
            ValidationIssue(
                severity,
                "gpu_required_insufficient" if require_gpu else "gpu_insufficient",
                f"nvidia-smi reports {result.count} GPU(s); requested "
                f"gpu_count={resources.gpu_count}. Model memory fit is not evaluated.",
                field="spec.resources.gpu_count",
                unsupported=require_gpu,
            )
        )
    if resources.gpu_device_ids:
        visible = {str(gpu.index) for gpu in result.gpus} | {gpu.uuid for gpu in result.gpus}
        missing = [device for device in resources.gpu_device_ids if device not in visible]
        if missing:
            issues.append(
                ValidationIssue(
                    severity,
                    "gpu_device_unverified" if not require_gpu else "gpu_device_missing",
                    f"could not match requested GPU device IDs to nvidia-smi: "
                    f"{', '.join(missing)}. Use an index or UUID, not a PCI bus ID.",
                    field="spec.resources.gpu_device_ids",
                    unsupported=require_gpu,
                )
            )
    issues.append(
        ValidationIssue(
            Severity.info,
            "model_fit_not_evaluated",
            "GPU memory was measured but model fit is not evaluated without a measured "
            "memory profile; use benchmark or profiling data before claiming capacity.",
            field="spec.resources",
        )
    )
    return issues


def _image_issues(
    deployment: InferenceDeployment,
    adapter: RuntimeAdapter,
    services: Services,
) -> list[ValidationIssue]:
    images = adapter.images(deployment)
    environment = services.docker.probe()
    if not environment.cli_available:
        return [
            ValidationIssue(
                Severity.warning,
                "image_check_skipped",
                "Docker CLI is unavailable; image existence was not checked "
                + (f"({environment.error})" if environment.error else ""),
                field="spec.runtime.image",
            )
        ]
    issues: list[ValidationIssue] = []
    for image in images:
        try:
            result = services.docker.manifest_inspect(image)
        except DockerCommandError as exc:
            issues.append(
                ValidationIssue(
                    Severity.error,
                    "image_check_failed",
                    f"could not inspect image {image}: {exc}",
                    field="spec.runtime.image",
                )
            )
            continue
        if not result.ok:
            detail = (result.stderr or result.stdout).strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            issues.append(
                ValidationIssue(
                    Severity.error,
                    "image_not_found",
                    f"image is not available or not accessible: {image}{suffix}",
                    field="spec.runtime.image",
                )
            )
    return issues


def validate_deployment(
    loaded: LoadedDeployment,
    services: Services,
    options: ValidationOptions | None = None,
) -> ValidationOutcome:
    options = options or ValidationOptions()
    adapter = services.registry.get(loaded.deployment.spec.engine)
    report = ValidationReport(issues=adapter.validate(loaded.deployment))
    report.extend(_gpu_issues(loaded.deployment, services, require_gpu=options.require_gpu))
    if options.check_image:
        report.extend(_image_issues(loaded.deployment, adapter, services))
    return ValidationOutcome(loaded=loaded, adapter=adapter, report=report)
