"""Host capability ports: ports, GPUs and template discovery."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


class PortChecker(Protocol):
    def is_available(self, host: str, port: int) -> bool:
        """Return True when a TCP socket can bind host:port."""


@dataclass(frozen=True)
class GpuInfo:
    index: int
    uuid: str
    name: str
    memory_total_mb: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "uuid": self.uuid,
            "name": self.name,
            "memory_total_mb": self.memory_total_mb,
        }


@dataclass(frozen=True)
class GpuProbeResult:
    available: bool
    gpus: list[GpuInfo] = field(default_factory=list)
    error: str | None = None
    measured: bool = True

    @property
    def count(self) -> int:
        return len(self.gpus)


class GpuProbe(Protocol):
    def probe(self) -> GpuProbeResult:
        """Query NVIDIA GPUs without raising when nvidia-smi is absent."""


@dataclass(frozen=True)
class TemplateInfo:
    engine: str
    name: str
    path: Path
    description: str


class TemplateCatalog(Protocol):
    def list(self, engine: str | None = None) -> Sequence[TemplateInfo]:
        """List packaged templates, optionally filtered by adapter name."""

    def find(self, engine: str) -> Sequence[TemplateInfo]:
        """Templates for one engine; empty when the engine has none."""
