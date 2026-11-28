"""Socket-based port checks and nvidia-smi probing."""

from __future__ import annotations

import shutil
import socket
import subprocess

from inference_runtime_manager.ports.resources import GpuInfo, GpuProbeResult


class SocketPortChecker:
    def is_available(self, host: str, port: int) -> bool:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False
        finally:
            sock.close()


class NvidiaSmiGpuProbe:
    def __init__(self, timeout: float = 5.0) -> None:
        self._timeout = timeout

    def probe(self) -> GpuProbeResult:
        executable = shutil.which("nvidia-smi")
        if executable is None:
            return GpuProbeResult(
                available=False,
                error="nvidia-smi was not found in PATH; GPU capacity is unknown",
            )
        command = [
            executable,
            "--query-gpu=index,uuid,name,memory.total",
            "--format=csv,noheader,nounits",
        ]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self._timeout,
                shell=False,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return GpuProbeResult(
                available=False,
                error=f"nvidia-smi failed: {exc}",
            )
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            return GpuProbeResult(
                available=False,
                error=f"nvidia-smi exited with status {completed.returncode}{suffix}",
            )
        gpus: list[GpuInfo] = []
        for line in completed.stdout.splitlines():
            if not line.strip():
                continue
            parts = [part.strip() for part in line.split(",", 3)]
            if len(parts) < 4:
                continue
            try:
                index = int(parts[0])
            except ValueError:
                continue
            memory: int | None
            try:
                memory = int(float(parts[3]))
            except ValueError:
                memory = None
            gpus.append(
                GpuInfo(
                    index=index,
                    uuid=parts[1],
                    name=parts[2],
                    memory_total_mb=memory,
                )
            )
        if not gpus:
            return GpuProbeResult(
                available=False,
                error="nvidia-smi returned no GPUs",
            )
        return GpuProbeResult(available=True, gpus=gpus)
