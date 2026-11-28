"""Log streaming use case."""

from __future__ import annotations

from collections.abc import Iterator

from inference_runtime_manager.application.context import Services, require_docker
from inference_runtime_manager.domain.errors import OperationError
from inference_runtime_manager.domain.state import DeploymentRecord
from inference_runtime_manager.infrastructure.redaction import redact_lines


def deployment_logs(
    services: Services,
    name: str,
    *,
    tail: int = 200,
    follow: bool = False,
) -> Iterator[str]:
    if tail < 0:
        raise OperationError("--tail must be zero or greater")
    record = services.state.get_deployment(name)
    compose_file = services.state.resolve(record.compose_file)
    if not compose_file.is_file():
        raise OperationError(f"compose file is missing for deployment {name}: {compose_file}")
    require_docker(services)
    return redact_lines(
        services.docker.stream_logs(
            compose_file,
            record.project_name,
            tail=tail,
            follow=follow,
        )
    )


def deployment_log_tail(services: Services, record: DeploymentRecord, lines: int = 30) -> str:
    compose_file = services.state.resolve(record.compose_file)
    if not compose_file.is_file():
        return ""
    collected: list[str] = []
    try:
        for line in services.docker.stream_logs(
            compose_file, record.project_name, tail=lines, follow=False
        ):
            collected.append(line)
    except Exception:
        return "\n".join(collected[-lines:])
    return "\n".join(collected[-lines:])
