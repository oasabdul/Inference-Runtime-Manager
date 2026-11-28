"""Deployment orchestration with preflight checks, readiness polling and rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.application.context import Services, require_docker
from inference_runtime_manager.application.health import HealthChecker
from inference_runtime_manager.application.loading import load_and_resolve
from inference_runtime_manager.application.logs import deployment_log_tail
from inference_runtime_manager.application.ports import check_ports, reservations_for
from inference_runtime_manager.application.validation import (
    ValidationOptions,
    validate_deployment,
)
from inference_runtime_manager.domain.compose import ComposePlan
from inference_runtime_manager.domain.config import LoadedDeployment
from inference_runtime_manager.domain.errors import (
    DeploymentConflictError,
    DockerCommandError,
    OperationError,
    UnsupportedEnvironmentError,
    ValidationFailedError,
)
from inference_runtime_manager.domain.state import (
    DeploymentRecord,
    HealthStatus,
    Phase,
    ProbeRecord,
)
from inference_runtime_manager.domain.validation import ValidationIssue
from inference_runtime_manager.infrastructure.compose import render_compose_yaml
from inference_runtime_manager.ports.docker import CommandResult


@dataclass(frozen=True)
class DeployOutcome:
    loaded: LoadedDeployment
    adapter: RuntimeAdapter
    plan: ComposePlan
    record: DeploymentRecord
    dry_run: bool
    commands: list[str]
    warnings: list[ValidationIssue] = field(default_factory=list)
    health: HealthStatus | None = None
    compose_result: CommandResult | None = None


def _model_identifier(deployment) -> str:
    model = deployment.spec.model
    if model.source == "huggingface" and model.revision:
        return f"{model.id}@{model.revision}"
    return model.id


def build_record(
    loaded: LoadedDeployment,
    adapter: RuntimeAdapter,
    plan: ComposePlan,
    *,
    now: datetime,
) -> DeploymentRecord:
    deployment = loaded.deployment
    name = deployment.metadata.name
    state_dir = f"deployments/{name}"
    probe: ProbeRecord = adapter.probe(deployment)
    reservations = reservations_for(adapter, deployment)
    return DeploymentRecord(
        name=name,
        engine=deployment.spec.engine,
        adapter=adapter.name,
        api_protocol=adapter.api_protocol,
        project_name=plan.project_name,
        state_dir=state_dir,
        compose_file=f"{state_dir}/compose.yaml",
        source_config=str(loaded.path),
        image=plan.images[0],
        images=list(plan.images),
        endpoint_url=plan.endpoint_url,
        health_url=plan.health_url,
        metrics_url=plan.metrics_url,
        model_id=_model_identifier(deployment),
        served_model_name=adapter.served_model_name(deployment),
        model_cache_path=adapter.model_cache_path(deployment),
        host=deployment.spec.serving.host,
        port=deployment.spec.serving.port,
        gpu_count=deployment.spec.resources.gpu_count,
        services=list(plan.service_names),
        published_ports=reservations,
        probe=probe,
        phase=Phase.running,
        created_at=now,
        updated_at=now,
    )


def compose_up_command(compose_file, project: str) -> str:
    return f"docker compose -f {compose_file} -p {project} up -d --remove-orphans"


def _commands(compose_file, project: str) -> list[str]:
    return [compose_up_command(compose_file, project)]


def _rollback(
    services: Services,
    record: DeploymentRecord,
    *,
    reason: str,
) -> str:
    """Stop containers and remove only state created by this deploy.

    If ``docker compose down`` fails, state is preserved so the operator can
    inspect and clean it up; no pre-existing state is ever removed.
    """
    compose_file = services.state.resolve(record.compose_file)
    down_error: str | None = None
    if compose_file.is_file():
        try:
            services.docker.compose_down(compose_file, record.project_name)
        except Exception as exc:  # noqa: BLE001 - best-effort rollback
            down_error = str(exc)
    services.state.append_operation_log(
        record.name,
        {"event": "deploy_failed", "reason": reason[:2000], "rollback_error": down_error},
    )
    if down_error is None:
        try:
            services.state.remove_deployment_dir(record.name)
        except Exception as exc:  # noqa: BLE001 - surface cleanup issue in error text
            return f"rollback left state because directory removal failed: {exc}"
        return "containers stopped and new state removed"
    return (
        "rollback could not stop containers; state was preserved at "
        f"{services.state.resolve(record.state_dir)}: {down_error}"
    )


def wait_for_ready(
    services: Services,
    record: DeploymentRecord,
    *,
    startup_timeout: float,
    interval: float,
) -> HealthStatus:
    checker = HealthChecker(services)
    deadline = services.clock.monotonic() + startup_timeout
    last: HealthStatus | None = None
    while True:
        containers = None
        try:
            containers = services.docker.compose_ps(
                services.state.resolve(record.compose_file), record.project_name
            )
        except DockerCommandError:
            containers = None
        last = checker.check(record, containers)
        ready = last.state == "ok" and (
            last.model.state == "ready" or record.probe.model_probe.kind.value == "none"
        )
        if ready:
            return last
        remaining = deadline - services.clock.monotonic()
        if remaining <= 0:
            break
        services.clock.sleep(min(max(interval, 0.1), remaining))
    detail = last.detail if last else "no health result"
    raise OperationError(
        f"deployment did not become ready within {startup_timeout:g}s; last status: {detail}"
    )


def deploy(
    services: Services,
    config_path: str,
    *,
    name: str | None = None,
    dry_run: bool = False,
    yes: bool = False,
    require_gpu: bool = False,
) -> DeployOutcome:
    del yes  # deploy is non-destructive; --yes is accepted for CLI symmetry
    loaded, adapter = load_and_resolve(config_path, services, name_override=name)
    deployment = loaded.deployment
    validation = validate_deployment(
        loaded,
        services,
        ValidationOptions(require_gpu=require_gpu),
    )
    report = validation.report
    if report.has_errors:
        detail = "; ".join(f"{issue.code}: {issue.message}" for issue in report.errors)
        if report.unsupported:
            raise UnsupportedEnvironmentError(
                f"deployment is unsupported in this environment: {detail}"
            )
        raise ValidationFailedError(
            f"deployment failed validation: {detail}", issues=list(report.issues)
        )
    warnings = list(report.warnings)

    document = services.state.read_registry()
    if deployment.metadata.name in document.deployments:
        raise DeploymentConflictError(f"deployment already exists: {deployment.metadata.name}")
    state_directory = services.state.root / "deployments" / deployment.metadata.name
    if state_directory.exists():
        raise DeploymentConflictError(
            f"state directory already exists for deployment {deployment.metadata.name}: "
            f"{state_directory}. Inspect or remove it manually before deploying."
        )

    plan = adapter.render_compose(deployment, state_directory)
    reservations = reservations_for(adapter, deployment)
    check_ports(
        services,
        reservations,
        document.deployments,
        current_name=deployment.metadata.name,
        check_socket=not dry_run,
    )
    now = services.clock.now()
    record = build_record(loaded, adapter, plan, now=now)
    compose_file = services.state.resolve(record.compose_file)
    compose_yaml = render_compose_yaml(plan)
    commands = _commands(compose_file, record.project_name)

    if dry_run:
        return DeployOutcome(
            loaded=loaded,
            adapter=adapter,
            plan=plan,
            record=record,
            dry_run=True,
            commands=commands,
            warnings=warnings,
        )

    require_docker(services)
    services.state.create_deployment_dir(record.name)
    try:
        services.state.write_deployment_files(
            record.name,
            raw_config=loaded.raw_text,
            compose_yaml=compose_yaml,
            record=record,
        )
        services.state.append_operation_log(
            record.name,
            {
                "event": "deploy_started",
                "engine": adapter.name,
                "project": record.project_name,
                "image": record.image,
            },
        )
        compose_result = services.docker.compose_up(compose_file, record.project_name)
        health = wait_for_ready(
            services,
            record,
            startup_timeout=deployment.spec.health.startup_timeout_seconds,
            interval=deployment.spec.health.interval_seconds,
        )
        services.state.add_deployment(record)
        services.state.append_operation_log(
            record.name,
            {
                "event": "deploy_succeeded",
                "health": health.state,
                "model": health.model.state,
            },
        )
    except Exception as exc:  # noqa: BLE001 - every failure must roll back
        tail = ""
        if services.state.resolve(record.compose_file).is_file():
            try:
                tail = deployment_log_tail(services, record, lines=30)
            except Exception:  # noqa: BLE001
                tail = ""
        rollback = _rollback(services, record, reason=str(exc))
        suffix = f"\nlast logs:\n{tail}" if tail else ""
        raise OperationError(f"deployment failed: {exc}\nrollback: {rollback}{suffix}") from exc

    return DeployOutcome(
        loaded=loaded,
        adapter=adapter,
        plan=plan,
        record=record,
        dry_run=False,
        commands=commands,
        warnings=warnings,
        health=health,
        compose_result=compose_result,
    )
