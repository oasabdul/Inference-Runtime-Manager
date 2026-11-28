"""Compose plan value objects returned by runtime adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ComposePlan:
    project_name: str
    compose: dict[str, Any]
    primary_service: str
    service_names: tuple[str, ...]
    images: tuple[str, ...]
    endpoint_url: str
    health_url: str
    metrics_url: str | None
    notes: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.primary_service not in self.service_names:
            raise ValueError("primary_service must be one of service_names")
        if self.primary_service not in self.compose.get("services", {}):
            raise ValueError("primary_service must exist in the compose services mapping")
