from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from inference_runtime_manager.domain.errors import (
    DockerCommandError,
    DockerUnavailableError,
)
from inference_runtime_manager.infrastructure.docker import SubprocessDockerRunner


def _docker_binary(tmp_path: Path) -> str:
    binary = tmp_path / "docker"
    binary.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    binary.chmod(0o755)
    return str(binary)


def test_probe_all_available(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))
    calls: list[list[str]] = []

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(command)
        if "compose" in command:
            return subprocess.CompletedProcess(command, 0, "2.30.0\n", "")
        return subprocess.CompletedProcess(command, 0, "27.0.1\n", "")

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    environment = runner.probe()
    assert environment.available
    assert environment.compose_version == "2.30.0"
    assert environment.server_version == "27.0.1"
    assert any("compose" in command for command in calls)


def test_probe_missing_cli(tmp_path: Path) -> None:
    runner = SubprocessDockerRunner(executable=str(tmp_path / "missing-docker"))
    environment = runner.probe()
    assert not environment.cli_available
    assert not environment.available
    assert "not found" in (environment.error or "")


def test_probe_daemon_down(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        if "compose" in command:
            return subprocess.CompletedProcess(command, 0, "2.30.0\n", "")
        if command[-1] == "{{.Client.Version}}":
            return subprocess.CompletedProcess(command, 0, "27.0.1\n", "")
        return subprocess.CompletedProcess(command, 1, "", "Cannot connect to the Docker daemon")

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    environment = runner.probe()
    assert environment.cli_available
    assert not environment.daemon_available
    assert "daemon" in (environment.error or "")


def test_compose_up_argv_and_success(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))
    captured: list[list[str]] = []

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        captured.append(command)
        return subprocess.CompletedProcess(command, 0, "ok", "")

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    compose = tmp_path / "compose.yaml"
    result = runner.compose_up(compose, "pai-test")
    assert result.ok
    command = captured[0]
    assert command[1:5] == ["compose", "-f", str(compose), "-p"]
    assert command[5:9] == ["pai-test", "up", "-d", "--remove-orphans"]


def test_compose_failure_raises_redacted_error(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(command, 1, "", "failed with HF_TOKEN=secretvalue")

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    with pytest.raises(DockerCommandError) as caught:
        runner.compose_up(tmp_path / "compose.yaml", "pai-test")
    assert "secretvalue" not in str(caught.value)
    assert "compose up failed" in str(caught.value)


def test_command_timeout_raises(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 1))

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    with pytest.raises(DockerCommandError, match="timed out"):
        runner.compose_stop(tmp_path / "compose.yaml", "pai-test")


def test_missing_executable_raises(tmp_path: Path) -> None:
    runner = SubprocessDockerRunner(executable=str(tmp_path / "missing"))
    with pytest.raises(DockerUnavailableError):
        runner.pull("example/image:1")


def test_manifest_inspect_returns_result(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(command, 1, "", "no such manifest")

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    result = runner.manifest_inspect("example/missing:1")
    assert not result.ok
    assert "no such manifest" in result.stderr


def test_compose_ps_parses_json_array_and_restart_count(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))
    payload = json.dumps(
        [
            {
                "ID": "abc123",
                "Name": "pai-test-runtime-1",
                "Service": "runtime",
                "State": "running",
                "Status": "Up 2 minutes",
                "Health": "healthy",
                "ExitCode": 0,
                "Image": "vllm/vllm-openai:v0.6.3",
            }
        ]
    )

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        if "inspect" in command:
            return subprocess.CompletedProcess(command, 0, "2\n", "")
        return subprocess.CompletedProcess(command, 0, payload, "")

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    containers = runner.compose_ps(tmp_path / "compose.yaml", "pai-test")
    assert len(containers) == 1
    assert containers[0].service == "runtime"
    assert containers[0].restart_count == 2
    assert containers[0].running


def test_compose_ps_parses_json_lines(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))
    lines = "\n".join(
        [
            json.dumps({"ID": "1", "Service": "a", "State": "exited", "ExitCode": 3}),
            json.dumps({"ID": "2", "Service": "b", "State": "running", "ExitCode": 0}),
        ]
    )

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        if "inspect" in command:
            return subprocess.CompletedProcess(command, 0, "0\n", "")
        return subprocess.CompletedProcess(command, 0, lines, "")

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    containers = runner.compose_ps(tmp_path / "compose.yaml", "pai-test")
    assert [container.service for container in containers] == ["a", "b"]
    assert containers[0].exit_code == 3
    assert not containers[0].running


def test_compose_ps_empty(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))

    def fake_run(command, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("inference_runtime_manager.infrastructure.docker.subprocess.run", fake_run)
    assert runner.compose_ps(tmp_path / "compose.yaml", "pai-test") == []


class _FakeProc:
    def __init__(self, lines: list[str], code: int = 0, poll_value: int | None = 0):
        self.stdout = iter(lines)
        self._code = code
        self._poll_value = poll_value
        self.terminated = False

    def poll(self):
        return self._poll_value

    def wait(self, timeout=None):
        return self._code

    def terminate(self):
        self.terminated = True
        self._poll_value = 0

    def kill(self):
        self.terminated = True


def test_stream_logs_redacts_and_yields(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))
    process = _FakeProc(["hello\n", "token=secretvalue\n"])
    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.docker.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    lines = list(runner.stream_logs(tmp_path / "compose.yaml", "pai-test", tail=10))
    assert lines[0] == "hello"
    assert "secretvalue" not in lines[1]


def test_stream_logs_nonzero_raises(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))
    process = _FakeProc(["error text\n"], code=1)
    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.docker.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    with pytest.raises(DockerCommandError, match="logs failed"):
        list(runner.stream_logs(tmp_path / "compose.yaml", "pai-test"))


def test_stream_logs_follow_does_not_raise_on_nonzero(tmp_path: Path, monkeypatch) -> None:
    runner = SubprocessDockerRunner(executable=_docker_binary(tmp_path))
    process = _FakeProc(["line\n"], code=1)
    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.docker.subprocess.Popen",
        lambda *args, **kwargs: process,
    )
    assert list(runner.stream_logs(tmp_path / "compose.yaml", "pai-test", follow=True)) == ["line"]
