from __future__ import annotations

import socket
import subprocess

from inference_runtime_manager.domain.paths import (
    connect_host,
    endpoint_url,
    format_host,
    host_overlap,
    join_url,
)
from inference_runtime_manager.infrastructure.resources import (
    NvidiaSmiGpuProbe,
    SocketPortChecker,
)


def test_connect_host_maps_wildcards() -> None:
    assert connect_host("0.0.0.0") == "127.0.0.1"
    assert connect_host("::") == "127.0.0.1"
    assert connect_host("127.0.0.1") == "127.0.0.1"


def test_endpoint_url_brackets_ipv6() -> None:
    assert endpoint_url("::1", 8000) == "http://[::1]:8000"
    assert format_host("::1") == "[::1]"
    assert join_url("http://127.0.0.1:8000/", "/health") == "http://127.0.0.1:8000/health"


def test_host_overlap_rules() -> None:
    assert host_overlap("127.0.0.1", "127.0.0.1")
    assert host_overlap("0.0.0.0", "127.0.0.1")
    assert host_overlap("::", "127.0.0.1")
    assert not host_overlap("127.0.0.1", "127.0.0.2")


def test_port_checker_detects_bound_port() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    port = server.getsockname()[1]
    checker = SocketPortChecker()
    try:
        assert not checker.is_available("127.0.0.1", port)
    finally:
        server.close()


def test_port_checker_reports_free_port() -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    assert SocketPortChecker().is_available("127.0.0.1", port)


def test_nvidia_smi_probe_parses_csv(monkeypatch) -> None:
    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.resources.shutil.which",
        lambda name: "/usr/bin/nvidia-smi",
    )

    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="0, GPU-abc, NVIDIA H100, 81920\n1, GPU-def, NVIDIA H100, 81920\n",
            stderr="",
        )

    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.resources.subprocess.run", fake_run
    )
    result = NvidiaSmiGpuProbe().probe()
    assert result.available
    assert result.count == 2
    assert result.gpus[0].uuid == "GPU-abc"
    assert result.gpus[0].memory_total_mb == 81920
    assert result.gpus[1].index == 1


def test_nvidia_smi_missing_is_unknown(monkeypatch) -> None:
    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.resources.shutil.which",
        lambda name: None,
    )
    result = NvidiaSmiGpuProbe().probe()
    assert not result.available
    assert "not found" in (result.error or "")


def test_nvidia_smi_failure_is_unknown(monkeypatch) -> None:
    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.resources.shutil.which",
        lambda name: "/usr/bin/nvidia-smi",
    )

    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=9,
            stdout="",
            stderr="NVML: Driver/library version mismatch\n",
        )

    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.resources.subprocess.run", fake_run
    )
    result = NvidiaSmiGpuProbe().probe()
    assert not result.available
    assert "version mismatch" in (result.error or "")


def test_nvidia_smi_ignores_malformed_lines(monkeypatch) -> None:
    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.resources.shutil.which",
        lambda name: "/usr/bin/nvidia-smi",
    )

    def fake_run(*args, **kwargs):  # type: ignore[no-untyped-def]
        return subprocess.CompletedProcess(
            args=args[0],
            returncode=0,
            stdout="\nnot a csv\n0, GPU-x, GPU Name, N/A\n",
            stderr="",
        )

    monkeypatch.setattr(
        "inference_runtime_manager.infrastructure.resources.subprocess.run", fake_run
    )
    result = NvidiaSmiGpuProbe().probe()
    assert result.available
    assert result.gpus[0].memory_total_mb is None
