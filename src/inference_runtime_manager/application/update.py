"""Transactional in-place runtime updates for existing deployments."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.application.common import require_confirmation
from inference_runtime_manager.application.context import Services, require_docker
from inference_runtime_manager.application.deploy import (
    build_record,
    compose_up_command,
    wait_for_ready,
)
from inference_runtime_manager.application.logs import deployment_log_tail
from inference_runtime_manager.application.ports import check_ports, reservations_for
from inference_runtime_manager.domain.compose import ComposePlan
from inference_runtime_manager.domain.config import (
    InferenceDeployment,
    LoadedDeployment,
    dump_deployment,
    load_deployment_text,
)
from inference_runtime_manager.domain.errors import (
    OperationError,
    RuntimeManagerError,
    UnsupportedEnvironmentError,
    ValidationFailedError,
)
from inference_runtime_manager.domain.state import DeploymentRecord, HealthStatus
from inference_runtime_manager.domain.validation import ValidationIssue
from inference_runtime_manager.infrastructure.compose import render_compose_yaml


@dataclass(frozen=True)
class UpdateOutcome:
    previous: DeploymentRecord
    record: DeploymentRecord
    plan: ComposePlan
    dry_run: bool
    commands: list[str]
    warnings: list[ValidationIssue] = field(default_factory=list)
    health: HealthStatus | None = None


def _load_existing(services: Services, record: DeploymentRecord) -> LoadedDeployment:
    """Load the saved deployment document, preferring the original config directory.

    Relative local model and volume paths were resolved from the original
    configuration location at deploy time. Falling back to the deployment state
    directory keeps saved state usable after the source config is removed.
    """
    raw_config = services.state.read_deployment_config(record.name)
    state_path = services.state.resolve(record.state_dir) / "deployment.yaml"
    source_path = Path(record.source_config).expanduser()
    base_dir = source_path.parent if source_path.is_file() else state_path.parent
    return load_deployment_text(raw_config, path=state_path, base_dir=base_dir)


def _with_current_image(
    deployment: InferenceDeployment,
    previous: DeploymentRecord,
    image: str | None,
) -> InferenceDeployment:
    desired = image if image is not None else previous.image
    if not desired or desired == deployment.spec.runtime.image:
        return deployment
    return deployment.with_runtime_image(desired)


def _validate(adapter: RuntimeAdapter, deployment: InferenceDeployment) -> list[ValidationIssue]:
    issues = adapter.validate(deployment)
    errors = [issue for issue in issues if issue.severity.value == "error"]
    if errors:
        detail = "; ".join(f"{issue.code}: {issue.message}" for issue in errors)
        if any(issue.unsupported for issue in errors):
            raise UnsupportedEnvironmentError(
                f"deployment is unsupported in this environment: {detail}"
            )
        raise ValidationFailedError(f"deployment failed validation: {detail}", issues=list(issues))
    return [issue for issue in issues if issue.severity.value == "warning"]


def _read_text(path: Path, *, description: str) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise OperationError(f"cannot read {description} {path}: {exc}") from exc


def _restore_previous(
    services: Services,
    previous: DeploymentRecord,
    *,
    raw_config: str,
    compose_yaml: str,
    reason: str,
) -> str:
    try:
        services.state.write_deployment_files(
            previous.name,
            raw_config=raw_config,
            compose_yaml=compose_yaml,
            record=previous,
        )
    except Exception as exc:  # noqa: BLE001 - rollback must report every failure
        services.state.append_operation_log(
            previous.name,
            {"event": "update_failed", "reason": reason[:2000], "rollback_error": str(exc)},
        )
        return f"could not restore previous compose/image: {exc}"

    try:
        services.docker.compose_up(
            services.state.resolve(previous.compose_file),
            previous.project_name,
        )
    except Exception as exc:  # noqa: BLE001 - best-effort container recovery
        services.state.append_operation_log(
            previous.name,
            {
                "event": "update_failed",
                "reason": reason[:2000],
                "rollback_error": f"previous containers could not be started: {exc}",
            },
        )
        return (
            "previous compose/image files were restored, but the previous containers "
            f"could not be started: {exc}"
        )

    services.state.append_operation_log(
        previous.name,
        {
            "event": "update_failed",
            "reason": reason[:2000],
            "rollback": "previous compose/image restored",
        },
    )
    return "previous compose/image restored and the previous containers were restarted"


def update_deployment(
    services: Services,
    name: str,
    *,
    image: str | None = None,
    dry_run: bool = False,
    yes: bool = False,
) -> UpdateOutcome:
    """Update an existing deployment image in place and roll back on failure."""
    require_confirmation(yes=yes, dry_run=dry_run, action=f"update {name}")
    previous = services.state.get_deployment(name)
    loaded = _load_existing(services, previous)
    adapter = services.registry.get(loaded.deployment.spec.engine)
    deployment = _with_current_image(loaded.deployment, previous, image)
    warnings = _validate(adapter, deployment)

    state_dir = services.state.resolve(previous.state_dir)
    plan = adapter.render_compose(deployment, state_dir)
    reservations = reservations_for(adapter, deployment)
    check_ports(
        services,
        reservations,
        services.state.read_registry().deployments,
        current_name=name,
        check_socket=False,
    )

    new_config = dump_deployment(deployment)
    now = services.clock.now()
    record = build_record(
        replace(loaded, deployment=deployment, raw_text=new_config),
        adapter,
        plan,
        now=now,
    )
    record = record.model_copy(
        update={
            "created_at": previous.created_at,
            "source_config": previous.source_config,
        }
    )
    compose_file = services.state.resolve(record.compose_file)
    if not compose_file.is_file():
        raise OperationError(
            f"compose file is missing for deployment {name}: {compose_file}. "
            "Refusing to update state; inspect the deployment directory manually."
        )
    old_compose = _read_text(compose_file, description="compose file")
    old_config = loaded.raw_text

    commands = [f"docker pull {image_ref}" for image_ref in plan.images]
    commands.append(compose_up_command(compose_file, record.project_name))
    if dry_run:
        return UpdateOutcome(
            previous=previous,
            record=record,
            plan=plan,
            dry_run=True,
            commands=commands,
            warnings=warnings,
        )

    require_docker(services)
    for image_ref in plan.images:
        try:
            result = services.docker.pull(image_ref)
        except RuntimeManagerError as exc:
            raise OperationError(
                f"failed to pull image {image_ref}: {exc}; deployment was not changed"
            ) from exc
        if not result.ok:
            detail = (result.stderr or result.stdout).strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            raise OperationError(
                f"failed to pull image {image_ref}{suffix}; deployment was not changed"
            )

    try:
        services.state.write_deployment_files(
            record.name,
            raw_config=new_config,
            compose_yaml=render_compose_yaml(plan),
            record=record,
        )
        services.state.append_operation_log(
            record.name,
            {
                "event": "update_started",
                "from_image": previous.image,
                "to_image": record.image,
                "project": record.project_name,
            },
        )
        services.docker.compose_up(compose_file, record.project_name)
        health = wait_for_ready(
            services,
            record,
            startup_timeout=record.probe.startup_timeout_seconds,
            interval=record.probe.interval_seconds,
        )
        services.state.update_deployment(record)
    except Exception as exc:  # noqa: BLE001 - every failure must restore the previous state
        tail = ""
        if compose_file.is_file():
            try:
                tail = deployment_log_tail(services, record, lines=30)
            except Exception:  # noqa: BLE001
                tail = ""
        rollback = _restore_previous(
            services,
            previous,
            raw_config=old_config,
            compose_yaml=old_compose,
            reason=str(exc),
        )
        suffix = f"\nlast logs:\n{tail}" if tail else ""
        raise OperationError(f"update failed: {exc}\nrollback: {rollback}{suffix}") from exc

    services.state.append_operation_log(
        record.name,
        {
            "event": "update_succeeded",
            "from_image": previous.image,
            "to_image": record.image,
            "health": health.state,
            "model": health.model.state,
        },
    )
    return UpdateOutcome(
        previous=previous,
        record=record,
        plan=plan,
        dry_run=False,
        commands=commands,
        warnings=warnings,
        health=health,
    )
