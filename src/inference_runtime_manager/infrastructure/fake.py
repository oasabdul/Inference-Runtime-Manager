"""Deterministic test doubles used by unit tests and ``inference-runtime demo``.

These are intentionally in the package (not tests/) so the demo command can use
the same fake backend without any Docker daemon or NVIDIA hardware.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path

from inference_runtime_manager.domain.errors import DockerCommandError
from inference_runtime_manager.domain.state import ContainerInfo
from inference_runtime_manager.ports.docker import CommandResult, DockerEnvironment
from inference_runtime_manager.ports.http import HttpRequestError, HttpResponse
from inference_runtime_manager.ports.resources import GpuInfo, GpuProbeResult


def _result(
    argv: list[str], *, returncode: int = 0, stdout: str = "", stderr: str = ""
) -> CommandResult:
    return CommandResult(
        argv=tuple(argv),
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        duration_seconds=0.001,
    )


class FakeDockerRunner:
    def __init__(
        self,
        *,
        container_services: list[str] | None = None,
        log_lines: list[str] | None = None,
    ) -> None:
        self.container_services = container_services or ["runtime"]
        self.log_lines = log_lines or [
            "runtime  | fake engine ready",
            "runtime  | listening on 0.0.0.0:8000",
        ]
        self.calls: list[str] = []
        self.running = False
        self.pull_failures: set[str] = set()
        self.missing_images: set[str] = set()
        self.fail_probe = False
        self.daemon_available = True
        self.fail_up = False
        self.fail_down = False
        self.fail_stop = False
        self.fail_restart = False
        self.restart_count = 0
        self.compose_version = "2.30.0"

    def probe(self) -> DockerEnvironment:
        if self.fail_probe:
            return DockerEnvironment(
                cli_available=False,
                daemon_available=False,
                compose_available=False,
                error="docker CLI not found (fake)",
            )
        if not self.daemon_available:
            return DockerEnvironment(
                cli_available=True,
                daemon_available=False,
                compose_available=True,
                cli_version="27.0.0",
                compose_version=self.compose_version,
                error="Cannot connect to the Docker daemon (fake)",
            )
        return DockerEnvironment(
            cli_available=True,
            daemon_available=True,
            compose_available=True,
            cli_version="27.0.0",
            server_version="27.0.0",
            compose_version=self.compose_version,
        )

    def pull(self, image: str, *, timeout: float = 1800.0) -> CommandResult:
        self.calls.append(f"pull:{image}")
        if image in self.pull_failures:
            return _result(
                ["docker", "pull", image],
                returncode=1,
                stderr="denied: requested access to the resource is denied",
            )
        return _result(["docker", "pull", image], stdout=f"pulled {image}")

    def manifest_inspect(self, image: str, *, timeout: float = 60.0) -> CommandResult:
        self.calls.append(f"manifest:{image}")
        if image in self.missing_images:
            return _result(
                ["docker", "manifest", "inspect", image],
                returncode=1,
                stderr=f"no such manifest: {image}",
            )
        return _result(["docker", "manifest", "inspect", image], stdout="{}")

    def compose_up(
        self, compose_file: Path, project_name: str, *, timeout: float = 600.0
    ) -> CommandResult:
        self.calls.append(f"up:{project_name}")
        if self.fail_up:
            raise DockerCommandError(
                "docker compose up failed with status 1: fake failure",
                command=("docker", "compose", "up"),
                stderr="fake failure",
            )
        self.running = True
        return _result(["docker", "compose", "up"], stdout="started")

    def compose_down(
        self, compose_file: Path, project_name: str, *, timeout: float = 120.0
    ) -> CommandResult:
        self.calls.append(f"down:{project_name}")
        self.running = False
        if self.fail_down:
            raise DockerCommandError(
                "docker compose down failed with status 1: fake failure",
                command=("docker", "compose", "down"),
                stderr="fake failure",
            )
        return _result(["docker", "compose", "down"])

    def compose_stop(
        self, compose_file: Path, project_name: str, *, timeout: float = 120.0
    ) -> CommandResult:
        self.calls.append(f"stop:{project_name}")
        self.running = False
        if self.fail_stop:
            raise DockerCommandError("docker compose stop failed (fake)")
        return _result(["docker", "compose", "stop"])

    def compose_restart(
        self, compose_file: Path, project_name: str, *, timeout: float = 180.0
    ) -> CommandResult:
        self.calls.append(f"restart:{project_name}")
        if self.fail_restart:
            raise DockerCommandError("docker compose restart failed (fake)")
        self.running = True
        return _result(["docker", "compose", "restart"])

    def compose_ps(
        self, compose_file: Path, project_name: str, *, timeout: float = 30.0
    ) -> list[ContainerInfo]:
        self.calls.append(f"ps:{project_name}")
        state = "running" if self.running else "exited"
        return [
            ContainerInfo(
                id=f"fake-{service}",
                name=f"{project_name}-{service}-1",
                service=service,
                state=state,
                status="Up 1 minute" if self.running else "Exited (0) 1 minute ago",
                health="healthy" if self.running else "",
                exit_code=0,
                restart_count=self.restart_count,
                image="fake/image:test",
            )
            for service in self.container_services
        ]

    def stream_logs(
        self,
        compose_file: Path,
        project_name: str,
        *,
        tail: int = 200,
        follow: bool = False,
    ) -> Iterator[str]:
        self.calls.append(f"logs:{project_name}:{tail}:{int(follow)}")
        selected = self.log_lines[-tail:] if tail > 0 else []
        yield from selected


class FakeHttpClient:
    def __init__(self, *, model_ids: list[str] | None = None) -> None:
        self.model_ids = model_ids or [
            "qwen-chat",
            "llama-3.1-8b",
            "identity",
            "test-chat",
        ]
        self.unavailable = False
        self.status_overrides: dict[str, int] = {}
        self.body_overrides: dict[str, str] = {}
        self.sequences: dict[str, list[object]] = {}
        self.calls: list[str] = []
        self.auth_headers: list[bool] = []

    def get(
        self,
        url: str,
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        from urllib.parse import urlsplit

        path = urlsplit(url).path
        self.calls.append(path)
        self.auth_headers.append(bool(headers and "Authorization" in headers))
        sequence = self.sequences.get(path)
        if sequence:
            item = sequence.pop(0)
            if isinstance(item, HttpRequestError):
                raise item
            if isinstance(item, HttpResponse):
                return item
        if self.unavailable:
            raise HttpRequestError("connection refused (fake)", kind="connection_error")
        if path in self.status_overrides:
            code = self.status_overrides[path]
        elif path == "/health" or path == "/v2/health/ready" or path == "/v1/models":
            code = 200
        elif path.startswith("/v2/models/") and path.endswith("/ready"):
            model = path.split("/")[3]
            code = 200 if model in self.model_ids else 404
        elif path == "/metrics":
            code = 200
        else:
            code = 404
        if path in self.body_overrides:
            body = self.body_overrides[path]
        elif path == "/v1/models":
            body = json.dumps(
                {"object": "list", "data": [{"id": model_id} for model_id in self.model_ids]}
            )
        elif path == "/health":
            body = json.dumps({"status": "healthy"})
        elif path == "/v2/health/ready":
            body = ""
        else:
            body = "{}"
        return HttpResponse(
            status_code=code,
            text=body,
            headers={"content-type": "application/json"},
            elapsed_ms=1,
        )


class FakeClock:
    def __init__(self) -> None:
        self._monotonic = 0.0
        self._now = datetime(2026, 11, 28, 0, 0, 0, tzinfo=UTC)

    def monotonic(self) -> float:
        return self._monotonic

    def sleep(self, seconds: float) -> None:
        self._monotonic += max(0.0, seconds)
        self._now = self._now.fromtimestamp(self._now.timestamp() + seconds, tz=UTC)

    def now(self) -> datetime:
        return self._now


class FakePortChecker:
    def __init__(self, *, unavailable: set[int] | None = None) -> None:
        self.unavailable = unavailable or set()
        self.calls: list[tuple[str, int]] = []

    def is_available(self, host: str, port: int) -> bool:
        self.calls.append((host, port))
        return port not in self.unavailable


class FakeGpuProbe:
    def __init__(
        self,
        *,
        available: bool = True,
        count: int = 1,
        error: str | None = None,
    ) -> None:
        self.available = available
        self.error = error
        self.gpus = [
            GpuInfo(
                index=index,
                uuid=f"GPU-fake-{index}",
                name="NVIDIA Fake GPU",
                memory_total_mb=24576,
            )
            for index in range(count)
        ]

    def probe(self) -> GpuProbeResult:
        return GpuProbeResult(
            available=self.available,
            gpus=self.gpus if self.available else [],
            error=self.error,
        )
