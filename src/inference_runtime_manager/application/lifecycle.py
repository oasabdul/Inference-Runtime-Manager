"""Stop, restart and remove use cases."""

from __future__ import annotations

from dataclasses import dataclass, field

from inference_runtime_manager.application.common import require_confirmation
from inference_runtime_manager.application.context import Services, require_docker
from inference_runtime_manager.application.deploy import wait_for_ready
from inference_runtime_manager.domain.errors import (
    DeploymentNotFoundError,
    OperationError,
    RemovalRefusedError,
)
from inference_runtime_manager.domain.paths import host_overlap
from inference_runtime_manager.domain.state import DeploymentRecord, HealthStatus, Phase
from inference_runtime_manager.ports.docker import CommandResult


@dataclass(frozen=True)
class LifecycleOutcome:
    action: str
    record: DeploymentRecord
    dry_run: bool
    commands: list[str] = field(default_factory=list)
    result: CommandResult | None = None
    health: HealthStatus | None = None


def _compose_path(services: Services, record: DeploymentRecord):
    path = services.state.resolve(record.compose_file)
    if not path.is_file():
        raise OperationError(
            f"compose file is missing for deployment {record.name}: {path}. "
            "Refusing to modify state; inspect the deployment directory manually."
        )
    return path


def stop_deployment(
    services: Services,
    name: str,
    *,
    dry_run: bool = False,
    yes: bool = False,
) -> LifecycleOutcome:
    require_confirmation(yes=yes, dry_run=dry_run, action=f"stop {name}")
    record = services.state.get_deployment(name)
    compose_file = _compose_path(services, record)
    command = f"docker compose -f {compose_file} -p {record.project_name} stop"
    if dry_run:
        return LifecycleOutcome(action="stop", record=record, dry_run=True, commands=[command])
    require_docker(services)
    result = services.docker.compose_stop(compose_file, record.project_name)
    updated = services.state.update_phase(record.name, Phase.stopped)
    services.state.append_operation_log(
        record.name, {"event": "stop_succeeded", "returncode": result.returncode}
    )
    return LifecycleOutcome(
        action="stop", record=updated, dry_run=False, commands=[command], result=result
    )


def restart_deployment(
    services: Services,
    name: str,
    *,
    dry_run: bool = False,
    yes: bool = False,
) -> LifecycleOutcome:
    require_confirmation(yes=yes, dry_run=dry_run, action=f"restart {name}")
    record = services.state.get_deployment(name)
    compose_file = _compose_path(services, record)
    command = f"docker compose -f {compose_file} -p {record.project_name} restart"
    if dry_run:
        return LifecycleOutcome(action="restart", record=record, dry_run=True, commands=[command])
    require_docker(services)
    result = services.docker.compose_restart(compose_file, record.project_name)
    try:
        health = wait_for_ready(
            services,
            record,
            startup_timeout=record.probe.startup_timeout_seconds,
            interval=record.probe.interval_seconds,
        )
    except OperationError:
        services.state.update_phase(record.name, Phase.unknown)
        services.state.append_operation_log(
            record.name, {"event": "restart_failed", "returncode": result.returncode}
        )
        raise
    updated = services.state.update_phase(record.name, Phase.running)
    services.state.append_operation_log(
        record.name, {"event": "restart_succeeded", "health": health.state}
    )
    return LifecycleOutcome(
        action="restart",
        record=updated,
        dry_run=False,
        commands=[command],
        result=result,
        health=health,
    )


def _shared_resource_conflicts(services: Services, record: DeploymentRecord) -> list[str]:
    document = services.state.read_registry()
    conflicts: list[str] = []
    for other_name, other in document.deployments.items():
        if other_name == record.name:
            continue
        if (
            record.model_cache_path
            and other.model_cache_path
            and record.model_cache_path == other.model_cache_path
        ):
            conflicts.append(
                f"model cache {record.model_cache_path!r} is also referenced by "
                f"deployment {other_name!r}"
            )
        for requested in record.published_ports:
            for reserved in other.published_ports:
                if requested.port == reserved.port and host_overlap(requested.host, reserved.host):
                    conflicts.append(
                        f"port {requested.host}:{requested.port} is also reserved by "
                        f"deployment {other_name!r}"
                    )
    return conflicts


def remove_deployment(
    services: Services,
    name: str,
    *,
    dry_run: bool = False,
    yes: bool = False,
    keep_state: bool = False,
) -> LifecycleOutcome:
    require_confirmation(yes=yes, dry_run=dry_run, action=f"remove {name}")
    try:
        record = services.state.get_deployment(name)
    except DeploymentNotFoundError:
        raise
    compose_file = _compose_path(services, record)
    conflicts = _shared_resource_conflicts(services, record)
    if conflicts:
        raise RemovalRefusedError(
            "refusing to remove deployment because shared resources are still in use: "
            + "; ".join(conflicts)
            + ". Remove the other deployment first."
        )
    commands = [
        f"docker compose -f {compose_file} -p {record.project_name} down --remove-orphans",
    ]
    if not keep_state:
        commands.append(f"rm -rf {services.state.resolve(record.state_dir)}")
    if dry_run:
        return LifecycleOutcome(action="remove", record=record, dry_run=True, commands=commands)
    require_docker(services)
    result = services.docker.compose_down(compose_file, record.project_name)
    services.state.append_operation_log(
        record.name,
        {"event": "remove_succeeded", "keep_state": keep_state},
    )
    services.state.remove_deployment(name)
    if not keep_state:
        try:
            services.state.remove_deployment_dir(name)
        except Exception as exc:  # noqa: BLE001
            raise OperationError(
                f"containers stopped and registry entry removed, but state directory "
                f"cleanup failed: {exc}"
            ) from exc
    return LifecycleOutcome(
        action="remove",
        record=record,
        dry_run=False,
        commands=commands,
        result=result,
    )
