"""Application service container (explicit dependency injection)."""

from __future__ import annotations

from dataclasses import dataclass

from inference_runtime_manager.adapters.registry import AdapterRegistry
from inference_runtime_manager.domain.errors import DockerUnavailableError
from inference_runtime_manager.ports.clock import Clock
from inference_runtime_manager.ports.docker import DockerEnvironment, DockerRunner
from inference_runtime_manager.ports.http import HttpClient
from inference_runtime_manager.ports.resources import GpuProbe, PortChecker, TemplateCatalog
from inference_runtime_manager.ports.state import StateStore


@dataclass(frozen=True)
class Services:
    registry: AdapterRegistry
    state: StateStore
    docker: DockerRunner
    http: HttpClient
    clock: Clock
    ports: PortChecker
    gpu: GpuProbe
    templates: TemplateCatalog


def require_docker(services: Services) -> DockerEnvironment:
    environment = services.docker.probe()
    if not environment.cli_available:
        raise DockerUnavailableError(
            "Docker CLI is not available" + (f": {environment.error}" if environment.error else "")
        )
    if not environment.daemon_available:
        raise DockerUnavailableError(
            "Docker daemon is not reachable"
            + (f": {environment.error}" if environment.error else "")
        )
    if not environment.compose_available:
        raise DockerUnavailableError(
            "Docker Compose v2 is not available; install the compose plugin"
            + (f": {environment.error}" if environment.error else "")
        )
    return environment
