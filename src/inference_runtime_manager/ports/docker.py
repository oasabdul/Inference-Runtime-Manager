"""Docker execution port."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from inference_runtime_manager.domain.state import ContainerInfo


@dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float

    @property
    def ok(self) -> bool:
        return self.returncode == 0


@dataclass(frozen=True)
class DockerEnvironment:
    cli_available: bool
    daemon_available: bool
    compose_available: bool
    cli_version: str | None = None
    server_version: str | None = None
    compose_version: str | None = None
    error: str | None = None

    @property
    def available(self) -> bool:
        return self.cli_available and self.daemon_available and self.compose_available


class DockerRunner(Protocol):
    """The lifecycle core depends only on this interface.

    Implementations must use ``shell=False``-equivalent command execution, set
    explicit timeouts, capture output, and never mutate global process state.
    """

    def probe(self) -> DockerEnvironment:
        """Inspect the Docker CLI, daemon and Compose v2 without raising."""

    def pull(self, image: str, *, timeout: float = 1800.0) -> CommandResult:
        """Run ``docker pull IMAGE``."""

    def manifest_inspect(self, image: str, *, timeout: float = 60.0) -> CommandResult:
        """Run ``docker manifest inspect IMAGE`` without pulling layers."""

    def compose_up(
        self, compose_file: Path, project_name: str, *, timeout: float = 600.0
    ) -> CommandResult:
        """Run ``docker compose ... up -d``."""

    def compose_down(
        self, compose_file: Path, project_name: str, *, timeout: float = 120.0
    ) -> CommandResult:
        """Run ``docker compose ... down`` (never with ``-v``)."""

    def compose_stop(
        self, compose_file: Path, project_name: str, *, timeout: float = 120.0
    ) -> CommandResult:
        """Run ``docker compose ... stop``."""

    def compose_restart(
        self, compose_file: Path, project_name: str, *, timeout: float = 180.0
    ) -> CommandResult:
        """Run ``docker compose ... restart``."""

    def compose_ps(
        self, compose_file: Path, project_name: str, *, timeout: float = 30.0
    ) -> list[ContainerInfo]:
        """Return container state, including stopped containers."""

    def stream_logs(
        self,
        compose_file: Path,
        project_name: str,
        *,
        tail: int = 200,
        follow: bool = False,
    ) -> Iterator[str]:
        """Yield log lines as they arrive and terminate children on unwind."""
