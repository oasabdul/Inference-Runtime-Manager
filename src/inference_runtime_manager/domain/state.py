"""Durable registry records and runtime observation value objects."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Phase(StrEnum):
    running = "running"
    stopped = "stopped"
    unknown = "unknown"


class ProbeKind(StrEnum):
    openai_models = "openai_models"
    triton_ready = "triton_ready"
    none = "none"


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelProbeRecord(_StrictModel):
    kind: ProbeKind = ProbeKind.none
    path: str | None = None
    expected: str | None = None

    @field_validator("path")
    @classmethod
    def _path_starts_with_slash(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith("/"):
            raise ValueError("model probe path must start with '/'")
        return value


class ProbeRecord(_StrictModel):
    health_path: str
    health_expected_status: int = 200
    timeout_seconds: float = 5.0
    interval_seconds: float = 10.0
    startup_timeout_seconds: float = 300.0
    metrics_path: str | None = "/metrics"
    api_key_env: str | None = None
    model_probe: ModelProbeRecord = Field(default_factory=ModelProbeRecord)

    @field_validator("health_path", "metrics_path")
    @classmethod
    def _validate_path(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith("/"):
            raise ValueError("probe path must start with '/'")
        return value

    @field_validator("timeout_seconds", "interval_seconds", "startup_timeout_seconds")
    @classmethod
    def _validate_timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("probe timings must be positive")
        return value


class PortReservation(_StrictModel):
    host: str
    port: int = Field(ge=1, le=65535)


class DeploymentRecord(_StrictModel):
    name: str
    engine: str
    adapter: str
    api_protocol: str = "openai"
    project_name: str
    state_dir: str
    compose_file: str
    source_config: str
    image: str
    images: list[str]
    endpoint_url: str
    health_url: str
    metrics_url: str | None = None
    model_id: str | None = None
    served_model_name: str | None = None
    model_cache_path: str | None = None
    host: str
    port: int
    gpu_count: int = 0
    services: list[str] = Field(default_factory=list)
    published_ports: list[PortReservation] = Field(default_factory=list)
    probe: ProbeRecord
    phase: Phase = Phase.running
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at")
    @classmethod
    def _require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        return value


class RegistryDocument(_StrictModel):
    version: Literal[1] = 1
    deployments: dict[str, DeploymentRecord] = Field(default_factory=dict)


class InstallationRecord(_StrictModel):
    engine: str
    image: str
    images: list[str]
    installed_at: datetime

    @field_validator("installed_at")
    @classmethod
    def _require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("installed_at must be timezone-aware")
        return value


class InstallationsDocument(_StrictModel):
    version: Literal[1] = 1
    engines: dict[str, InstallationRecord] = Field(default_factory=dict)


HEALTH_STATES = ("ok", "warning", "error", "unknown")
MODEL_STATES = ("ready", "not_ready", "unknown", "error")


@dataclass(frozen=True)
class ContainerInfo:
    id: str
    name: str
    service: str
    state: str
    status: str = ""
    health: str = ""
    exit_code: int = 0
    restart_count: int | None = None
    image: str = ""

    @property
    def running(self) -> bool:
        return self.state.lower() == "running"

    @property
    def docker_healthy(self) -> bool:
        return self.health.lower() == "healthy" or self.health == ""

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "service": self.service,
            "state": self.state,
            "status": self.status,
            "health": self.health,
            "exit_code": self.exit_code,
            "restart_count": self.restart_count,
            "image": self.image,
        }


@dataclass(frozen=True)
class CheckResult:
    name: str
    state: str
    detail: str
    url: str | None = None
    latency_ms: int | None = None

    def __post_init__(self) -> None:
        if self.state not in HEALTH_STATES:
            raise ValueError(f"invalid health state: {self.state}")

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "name": self.name,
            "state": self.state,
            "detail": self.detail,
        }
        if self.url is not None:
            payload["url"] = self.url
        if self.latency_ms is not None:
            payload["latency_ms"] = self.latency_ms
        return payload


@dataclass(frozen=True)
class ModelStatus:
    state: Literal["ready", "not_ready", "unknown", "error"] = "unknown"
    detail: str = ""

    def __post_init__(self) -> None:
        if self.state not in MODEL_STATES:
            raise ValueError(f"invalid model state: {self.state}")

    def to_dict(self) -> dict[str, str]:
        return {"state": self.state, "detail": self.detail}


@dataclass(frozen=True)
class HealthStatus:
    state: str
    checks: list[CheckResult] = field(default_factory=list)
    model: ModelStatus = field(default_factory=ModelStatus)
    detail: str = ""

    def __post_init__(self) -> None:
        if self.state not in HEALTH_STATES:
            raise ValueError(f"invalid health state: {self.state}")

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state,
            "detail": self.detail,
            "checks": [check.to_dict() for check in self.checks],
            "model": self.model.to_dict(),
        }


@dataclass
class StatusEntry:
    record: DeploymentRecord
    containers: list[ContainerInfo] = field(default_factory=list)
    health: HealthStatus = field(
        default_factory=lambda: HealthStatus(state="unknown", detail="not checked")
    )
    model: ModelStatus = field(default_factory=ModelStatus)
    recent_errors: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def container_state(self) -> str:
        if not self.containers:
            return "unknown"
        running = sum(1 for c in self.containers if c.running)
        if running == len(self.containers):
            return "running"
        if running == 0:
            return "stopped"
        return "degraded"

    @property
    def restart_count(self) -> int | None:
        values = [c.restart_count for c in self.containers if c.restart_count is not None]
        return sum(values) if values else None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.record.name,
            "engine": self.record.engine,
            "adapter": self.record.adapter,
            "api_protocol": self.record.api_protocol,
            "image": self.record.image,
            "images": self.record.images,
            "model_id": self.record.model_id,
            "served_model_name": self.record.served_model_name,
            "endpoint_url": self.record.endpoint_url,
            "health_url": self.record.health_url,
            "metrics_url": self.record.metrics_url,
            "host": self.record.host,
            "port": self.record.port,
            "gpu_count": self.record.gpu_count,
            "phase": self.record.phase.value,
            "container_state": self.container_state,
            "containers": [container.to_dict() for container in self.containers],
            "restart_count": self.restart_count,
            "health": self.health.to_dict(),
            "model": self.model.to_dict(),
            "recent_errors": list(self.recent_errors),
            "error": self.error,
            "created_at": self.record.created_at.isoformat(),
            "updated_at": self.record.updated_at.isoformat(),
            "compose_file": self.record.compose_file,
        }
