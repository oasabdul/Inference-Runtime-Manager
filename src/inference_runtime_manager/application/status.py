"""Status and health read use cases."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from inference_runtime_manager.application.context import Services, require_docker
from inference_runtime_manager.application.health import HealthChecker
from inference_runtime_manager.domain.errors import (
    DeploymentNotFoundError,
    DockerCommandError,
    OperationError,
)
from inference_runtime_manager.domain.state import (
    DeploymentRecord,
    HealthStatus,
    StatusEntry,
)
from inference_runtime_manager.infrastructure.redaction import redact

_ERROR_RE = re.compile(r"(?i)\b(?:error|failed|exception|fatal|traceback)\b")


@dataclass
class StatusOutcome:
    entries: list[StatusEntry] = field(default_factory=list)

    @property
    def had_runtime_error(self) -> bool:
        return any(entry.error is not None for entry in self.entries)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "deployments": [entry.to_dict() for entry in self.entries],
        }


def _recent_errors(services: Services, record: DeploymentRecord) -> list[str]:
    compose_file = services.state.resolve(record.compose_file)
    if not compose_file.is_file():
        return []
    try:
        stream = services.docker.stream_logs(
            compose_file, record.project_name, tail=40, follow=False
        )
        lines = []
        for line in stream:
            if _ERROR_RE.search(line):
                lines.append(redact(line)[:500])
            if len(lines) >= 5:
                break
        return lines
    except (DockerCommandError, OperationError):
        return []


def _status_entry(
    services: Services, record: DeploymentRecord, checker: HealthChecker
) -> StatusEntry:
    compose_file = services.state.resolve(record.compose_file)
    if not compose_file.is_file():
        return StatusEntry(
            record=record,
            health=checker.check(record, None),
            error=f"compose file is missing: {compose_file}",
        )
    try:
        containers = services.docker.compose_ps(compose_file, record.project_name)
    except DockerCommandError as exc:
        return StatusEntry(
            record=record,
            health=HealthStatus(state="unknown", detail=str(exc)),
            error=str(exc),
        )
    health = checker.check(record, containers)
    return StatusEntry(
        record=record,
        containers=containers,
        health=health,
        model=health.model,
        recent_errors=_recent_errors(services, record),
    )


def status_deployments(services: Services, name: str | None = None) -> StatusOutcome:
    document = services.state.read_registry()
    if name is not None:
        record = document.deployments.get(name)
        if record is None:
            raise DeploymentNotFoundError(f"deployment not found: {name}")
        records = [record]
    else:
        records = [document.deployments[key] for key in sorted(document.deployments)]
    if not records:
        return StatusOutcome(entries=[])
    require_docker(services)
    checker = HealthChecker(services)
    return StatusOutcome(entries=[_status_entry(services, record, checker) for record in records])
