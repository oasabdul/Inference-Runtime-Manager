"""Subprocess-based Docker and Docker Compose v2 runner."""

from __future__ import annotations

import contextlib
import json
import logging
import re
import shutil
import subprocess
import time
from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from inference_runtime_manager.domain.errors import DockerCommandError, DockerUnavailableError
from inference_runtime_manager.domain.state import ContainerInfo
from inference_runtime_manager.infrastructure.redaction import redact
from inference_runtime_manager.ports.docker import CommandResult, DockerEnvironment

logger = logging.getLogger("inference_runtime_manager.infrastructure.docker")

_VERSION_RE = re.compile(r"version\s+([0-9][^\s,]*)")


def _tail(text: str, lines: int = 8) -> str:
    entries = [line for line in text.strip().splitlines() if line.strip()]
    return "\n".join(entries[-lines:])


class SubprocessDockerRunner:
    def __init__(
        self,
        *,
        executable: str | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self._executable = executable or shutil.which("docker") or "docker"
        self._environ = dict(environ) if environ is not None else None
        self._resolved = (
            shutil.which(self._executable) if "/" not in self._executable else self._executable
        )

    def _ensure_executable(self) -> str:
        if self._resolved and Path(self._resolved).exists():
            return self._resolved
        found = shutil.which(self._executable)
        if found is None:
            raise DockerUnavailableError(
                "Docker CLI was not found in PATH. Install Docker Engine or Docker Desktop "
                "and ensure 'docker compose' (v2) is available."
            )
        self._resolved = found
        return found

    def _run(self, argv: list[str], *, timeout: float) -> CommandResult:
        executable = self._ensure_executable()
        command = [executable, *argv]
        logger.debug(
            "running docker command",
            extra={"context": {"command": " ".join(command)}},
        )
        started = time.monotonic()
        try:
            completed = subprocess.run(
                command,
                shell=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
                env=self._environ,
            )
        except subprocess.TimeoutExpired as exc:
            raise DockerCommandError(
                f"docker command timed out after {timeout:g}s: {' '.join(command)}",
                command=tuple(command),
            ) from exc
        except OSError as exc:
            raise DockerUnavailableError(f"failed to execute Docker: {exc}") from exc
        duration = time.monotonic() - started
        return CommandResult(
            argv=tuple(command),
            returncode=completed.returncode,
            stdout=redact(completed.stdout or ""),
            stderr=redact(completed.stderr or ""),
            duration_seconds=duration,
        )

    def probe(self) -> DockerEnvironment:
        if shutil.which(self._executable) is None:
            return DockerEnvironment(
                cli_available=False,
                daemon_available=False,
                compose_available=False,
                error="docker CLI not found in PATH",
            )
        cli_version: str | None = None
        try:
            cli_result = self._run(["version", "--format", "{{.Client.Version}}"], timeout=10)
            if cli_result.returncode == 0:
                cli_version = cli_result.stdout.strip()
            else:
                match = _VERSION_RE.search(cli_result.stderr or cli_result.stdout)
                cli_version = match.group(1) if match else None
        except (DockerUnavailableError, DockerCommandError) as exc:
            return DockerEnvironment(
                cli_available=False,
                daemon_available=False,
                compose_available=False,
                error=str(exc),
            )

        server_version: str | None = None
        daemon_error: str | None = None
        try:
            server = self._run(["version", "--format", "{{.Server.Version}}"], timeout=10)
            if server.returncode == 0:
                server_version = server.stdout.strip() or None
            else:
                daemon_error = _tail(server.stderr or server.stdout, 3)
        except (DockerUnavailableError, DockerCommandError) as exc:
            daemon_error = str(exc)

        compose_version: str | None = None
        compose_error: str | None = None
        try:
            compose = self._run(["compose", "version", "--short"], timeout=10)
            if compose.returncode == 0:
                compose_version = compose.stdout.strip() or None
            else:
                compose_error = _tail(compose.stderr or compose.stdout, 3)
        except (DockerUnavailableError, DockerCommandError) as exc:
            compose_error = str(exc)

        errors = [message for message in (daemon_error, compose_error) if message]
        return DockerEnvironment(
            cli_available=True,
            daemon_available=server_version is not None,
            compose_available=compose_version is not None,
            cli_version=cli_version,
            server_version=server_version,
            compose_version=compose_version,
            error="; ".join(errors) if errors else None,
        )

    def _compose(self, compose_file: Path, project_name: str) -> list[str]:
        return [
            "compose",
            "-f",
            str(compose_file),
            "-p",
            project_name,
        ]

    def pull(self, image: str, *, timeout: float = 1800.0) -> CommandResult:
        return self._run(["pull", image], timeout=timeout)

    def manifest_inspect(self, image: str, *, timeout: float = 60.0) -> CommandResult:
        return self._run(["manifest", "inspect", image], timeout=timeout)

    def _compose_action(
        self,
        action: list[str],
        compose_file: Path,
        project_name: str,
        *,
        timeout: float,
        description: str,
    ) -> CommandResult:
        result = self._run([*self._compose(compose_file, project_name), *action], timeout=timeout)
        if not result.ok:
            detail = _tail(result.stderr or result.stdout)
            raise DockerCommandError(
                f"docker compose {description} failed with status {result.returncode}"
                + (f":\n{detail}" if detail else ""),
                command=result.argv,
                stderr=detail,
            )
        return result

    def compose_up(
        self, compose_file: Path, project_name: str, *, timeout: float = 600.0
    ) -> CommandResult:
        return self._compose_action(
            ["up", "-d", "--remove-orphans"],
            compose_file,
            project_name,
            timeout=timeout,
            description="up",
        )

    def compose_down(
        self, compose_file: Path, project_name: str, *, timeout: float = 120.0
    ) -> CommandResult:
        return self._compose_action(
            ["down", "--remove-orphans"],
            compose_file,
            project_name,
            timeout=timeout,
            description="down",
        )

    def compose_stop(
        self, compose_file: Path, project_name: str, *, timeout: float = 120.0
    ) -> CommandResult:
        return self._compose_action(
            ["stop"],
            compose_file,
            project_name,
            timeout=timeout,
            description="stop",
        )

    def compose_restart(
        self, compose_file: Path, project_name: str, *, timeout: float = 180.0
    ) -> CommandResult:
        return self._compose_action(
            ["restart"],
            compose_file,
            project_name,
            timeout=timeout,
            description="restart",
        )

    def compose_ps(
        self, compose_file: Path, project_name: str, *, timeout: float = 30.0
    ) -> list[ContainerInfo]:
        result = self._run(
            [*self._compose(compose_file, project_name), "ps", "--all", "--format", "json"],
            timeout=timeout,
        )
        if not result.ok:
            detail = _tail(result.stderr or result.stdout)
            raise DockerCommandError(
                f"docker compose ps failed with status {result.returncode}"
                + (f": {detail}" if detail else ""),
                command=result.argv,
                stderr=detail,
            )
        containers = _parse_compose_ps(result.stdout)
        enriched: list[ContainerInfo] = []
        for container in containers:
            restart_count = container.restart_count
            if container.id:
                try:
                    inspected = self._run(
                        [
                            "inspect",
                            "--format",
                            "{{.RestartCount}}",
                            container.id,
                        ],
                        timeout=10,
                    )
                except (DockerCommandError, DockerUnavailableError):
                    inspected = None
                if inspected is not None and inspected.ok:
                    with contextlib.suppress(ValueError):
                        restart_count = int(inspected.stdout.strip())
            enriched.append(replace(container, restart_count=restart_count))
        return enriched

    def stream_logs(
        self,
        compose_file: Path,
        project_name: str,
        *,
        tail: int = 200,
        follow: bool = False,
    ) -> Iterator[str]:
        executable = self._ensure_executable()
        command = [
            executable,
            *self._compose(compose_file, project_name),
            "logs",
            "--no-color",
            "--tail",
            str(tail),
        ]
        if follow:
            command.append("--follow")
        logger.debug(
            "streaming docker compose logs",
            extra={"context": {"command": " ".join(command)}},
        )
        try:
            process = subprocess.Popen(
                command,
                shell=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=self._environ,
            )
        except OSError as exc:
            raise DockerUnavailableError(f"failed to execute Docker: {exc}") from exc

        captured: list[str] = []
        stopped_by_us = False
        try:
            assert process.stdout is not None
            for raw_line in process.stdout:
                line = raw_line.rstrip("\n")
                if len(captured) < 20:
                    captured.append(line)
                elif len(captured) == 20:
                    captured.append("...")
                yield redact(line)
        finally:
            if process.poll() is None:
                stopped_by_us = True
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if not follow and not stopped_by_us:
            returncode = process.wait()
            if returncode != 0:
                detail = _tail("\n".join(captured))
                raise DockerCommandError(
                    f"docker compose logs failed with status {returncode}"
                    + (f": {detail}" if detail else ""),
                    command=tuple(command),
                    stderr=detail,
                )


def _parse_compose_ps(stdout: str) -> list[ContainerInfo]:
    text = stdout.strip()
    if not text:
        return []
    documents: list[dict[str, Any]] = []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                documents.append(item)
    else:
        if isinstance(parsed, list):
            documents = [item for item in parsed if isinstance(item, dict)]
        elif isinstance(parsed, dict):
            documents = [parsed]
    containers: list[ContainerInfo] = []
    for document in documents:
        try:
            exit_code = int(document.get("ExitCode", 0) or 0)
        except (TypeError, ValueError):
            exit_code = 0
        containers.append(
            ContainerInfo(
                id=str(document.get("ID", "") or ""),
                name=str(document.get("Name", "") or ""),
                service=str(document.get("Service", "") or ""),
                state=str(document.get("State", "") or ""),
                status=str(document.get("Status", "") or ""),
                health=str(document.get("Health", "") or ""),
                exit_code=exit_code,
                restart_count=None,
                image=str(document.get("Image", "") or ""),
            )
        )
    return containers
