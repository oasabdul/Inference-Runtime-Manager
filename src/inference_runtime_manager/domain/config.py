"""Pydantic configuration models and YAML loading for ``InferenceDeployment``."""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .errors import ConfigurationError

_NAME_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_ENGINE_RE = re.compile(r"^[a-z][a-z0-9_-]*$")
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_REF_RE = re.compile(r"(?<!\$)\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_SHm_RE = re.compile(r"^[0-9]+(?:b|kb|mb|gb)?$")
_QUANT_RE = re.compile(r"^[a-z0-9][a-z0-9_+.-]*$")


def _no_control(value: str, field: str) -> str:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError(f"{field} must not contain control characters")
    return value


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Metadata(_StrictModel):
    name: str

    @field_validator("name")
    @classmethod
    def _validate_name(cls, value: str) -> str:
        if not _NAME_RE.match(value):
            raise ValueError(
                "name must match ^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$ "
                "(lowercase letters, digits and internal hyphens, max 63 characters)"
            )
        return value


class RuntimeSpec(_StrictModel):
    image: str | None = None
    version: str | None = None
    extra_args: list[str] = Field(default_factory=list)
    shm_size: str = "1gb"

    @field_validator("image")
    @classmethod
    def _validate_image(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = _no_control(value, "runtime.image").strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("runtime.image must be a non-empty image reference without whitespace")
        if value.count("@") > 1:
            raise ValueError("runtime.image must contain at most one digest separator '@'")
        return value

    @field_validator("version")
    @classmethod
    def _validate_version(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = _no_control(value, "runtime.version").strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("runtime.version must be a non-empty string without whitespace")
        return value

    @field_validator("extra_args")
    @classmethod
    def _validate_extra_args(cls, value: list[str]) -> list[str]:
        for arg in value:
            if not isinstance(arg, str) or not arg:
                raise ValueError("runtime.extra_args entries must be non-empty strings")
            _no_control(arg, "runtime.extra_args")
        return value

    @field_validator("shm_size")
    @classmethod
    def _validate_shm(cls, value: str) -> str:
        value = value.lower()
        if not _SHm_RE.match(value):
            raise ValueError("runtime.shm_size must look like '1gb', '512mb' or a byte count")
        return value


class ModelSpec(_StrictModel):
    id: str
    source: Literal["huggingface", "local", "s3"] = "huggingface"
    revision: str | None = None
    path: str | None = None
    quantization: str | None = None
    trust_remote_code: bool = False
    dtype: str | None = None

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        value = _no_control(value, "model.id").strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("model.id must be a non-empty identifier without whitespace")
        if any(ch in value for ch in ("\n", "\r", "\x00")):
            raise ValueError("model.id must not contain control characters")
        return value

    @field_validator("revision", "dtype")
    @classmethod
    def _validate_optional_token(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = _no_control(value, "model field").strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("model revision/dtype must be non-empty and contain no whitespace")
        return value

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str | None) -> str | None:
        if value is None:
            return value
        return _no_control(value, "model.path")

    @field_validator("quantization")
    @classmethod
    def _validate_quantization(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = value.lower()
        if not _QUANT_RE.match(value):
            raise ValueError("model.quantization must be a lowercase quantization label")
        return value

    @model_validator(mode="after")
    def _source_path_rules(self) -> ModelSpec:
        if self.source == "local" and not self.path:
            raise ValueError("model.path is required when model.source is 'local'")
        if self.source == "huggingface" and self.path:
            raise ValueError("model.path must be null when model.source is 'huggingface'")
        if self.source == "s3" and not self.path:
            raise ValueError("model.path is required when model.source is 's3'")
        return self


class ResourcesSpec(_StrictModel):
    gpu_count: int = Field(default=1, ge=0, le=128)
    gpu_device_ids: list[str] | None = None
    tensor_parallel_size: int = Field(default=1, ge=1, le=128)
    pipeline_parallel_size: int = Field(default=1, ge=1, le=128)
    gpu_memory_utilization: float = Field(default=0.9, gt=0.0, le=1.0)
    max_model_len: int | None = Field(default=None, ge=1)
    max_num_seqs: int | None = Field(default=None, ge=1)

    @field_validator("gpu_device_ids")
    @classmethod
    def _validate_device_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        if not value:
            raise ValueError("gpu_device_ids must be null or contain at least one device")
        for device in value:
            if not isinstance(device, str) or not device.strip():
                raise ValueError("gpu_device_ids entries must be non-empty strings")
            if any(ch.isspace() for ch in device):
                raise ValueError("gpu_device_ids entries must not contain whitespace")
        if len(set(value)) != len(value):
            raise ValueError("gpu_device_ids must not contain duplicates")
        return value

    @model_validator(mode="after")
    def _parallelism_rules(self) -> ResourcesSpec:
        needed = self.tensor_parallel_size * self.pipeline_parallel_size
        if self.gpu_count == 0 and needed > 1:
            raise ValueError("tensor/pipeline parallelism requires gpu_count >= 1")
        if self.gpu_count > 0 and needed > self.gpu_count:
            raise ValueError(
                "tensor_parallel_size * pipeline_parallel_size "
                f"({needed}) exceeds gpu_count ({self.gpu_count})"
            )
        if self.gpu_device_ids is not None and len(self.gpu_device_ids) != self.gpu_count:
            raise ValueError("len(gpu_device_ids) must equal gpu_count")
        if self.gpu_count == 0 and self.gpu_device_ids:
            raise ValueError("gpu_device_ids must be null when gpu_count is 0")
        return self


class ServingSpec(_StrictModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    served_model_name: str | None = None
    grpc_port: int | None = Field(default=None, ge=1, le=65535)
    metrics_port: int | None = Field(default=None, ge=1, le=65535)
    api_key_env: str | None = None

    @field_validator("host")
    @classmethod
    def _validate_host(cls, value: str) -> str:
        value = value.strip()
        if value == "localhost":
            return "127.0.0.1"
        try:
            ipaddress.ip_address(value)
        except ValueError as exc:
            raise ValueError(
                "serving.host must be an IP address (for example 127.0.0.1 or 0.0.0.0)"
            ) from exc
        return value

    @field_validator("served_model_name")
    @classmethod
    def _validate_served_name(cls, value: str | None) -> str | None:
        if value is None:
            return value
        value = _no_control(value, "serving.served_model_name").strip()
        if not value or any(ch.isspace() for ch in value):
            raise ValueError("serving.served_model_name must be non-empty without whitespace")
        if len(value) > 128:
            raise ValueError("serving.served_model_name must be at most 128 characters")
        return value

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not _ENV_KEY_RE.match(value):
            raise ValueError("serving.api_key_env must be an environment variable name")
        return value

    @model_validator(mode="after")
    def _port_rules(self) -> ServingSpec:
        ports = {"port": self.port}
        if self.grpc_port is not None:
            ports["grpc_port"] = self.grpc_port
        if self.metrics_port is not None:
            ports["metrics_port"] = self.metrics_port
        seen: dict[int, str] = {}
        for name, port in ports.items():
            if port in seen:
                raise ValueError(f"serving.{name} duplicates serving.{seen[port]} ({port})")
            seen[port] = name
        return self


class HealthSpec(_StrictModel):
    path: str = "/health"
    timeout_seconds: float = Field(default=5.0, gt=0.0, le=300.0)
    interval_seconds: float = Field(default=10.0, gt=0.0, le=600.0)
    startup_timeout_seconds: float = Field(default=300.0, gt=0.0, le=7200.0)
    expected_status: int = Field(default=200, ge=100, le=599)

    @field_validator("path")
    @classmethod
    def _validate_path(cls, value: str) -> str:
        if not value.startswith("/") or any(ch.isspace() for ch in value):
            raise ValueError("health.path must start with '/' and contain no whitespace")
        return value


class VolumeMount(_StrictModel):
    host: str
    container: str
    read_only: bool = True

    @field_validator("host")
    @classmethod
    def _validate_host(cls, value: str) -> str:
        value = _no_control(value, "volumes.host").strip()
        if not value:
            raise ValueError("volumes.host must not be empty")
        return value

    @field_validator("container")
    @classmethod
    def _validate_container(cls, value: str) -> str:
        value = _no_control(value, "volumes.container").strip()
        if not value.startswith("/") or ":" in value:
            raise ValueError("volumes.container must be an absolute path without ':'")
        return value


class DeploymentSpec(_StrictModel):
    engine: str
    runtime: RuntimeSpec = Field(default_factory=RuntimeSpec)
    model: ModelSpec
    resources: ResourcesSpec = Field(default_factory=ResourcesSpec)
    serving: ServingSpec = Field(default_factory=ServingSpec)
    env: dict[str, str] = Field(default_factory=dict)
    volumes: list[VolumeMount] = Field(default_factory=list)
    health: HealthSpec = Field(default_factory=HealthSpec)
    # Adapter-specific options are validated by the selected adapter. This is
    # the only extension point that intentionally does not use a fixed schema.
    engine_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("engine")
    @classmethod
    def _validate_engine(cls, value: str) -> str:
        value = value.strip().lower()
        if not _ENGINE_RE.match(value):
            raise ValueError("engine must match ^[a-z][a-z0-9_-]*$ (lowercase adapter name)")
        return value

    @field_validator("env")
    @classmethod
    def _validate_env(cls, value: dict[str, str]) -> dict[str, str]:
        for key, val in value.items():
            if not _ENV_KEY_RE.match(key):
                raise ValueError(f"invalid environment variable name: {key!r}")
            if not isinstance(val, str):
                raise ValueError(f"environment value for {key} must be a string")
            _no_control(val, f"env.{key}")
            if "\x00" in val:
                raise ValueError(f"environment value for {key} must not contain NUL")
        return value

    @field_validator("volumes")
    @classmethod
    def _validate_volumes(cls, value: list[VolumeMount]) -> list[VolumeMount]:
        seen: set[str] = set()
        for mount in value:
            if mount.container in seen:
                raise ValueError(f"duplicate volume container path: {mount.container}")
            seen.add(mount.container)
        return value


class InferenceDeployment(_StrictModel):
    apiVersion: Literal["pai/v1"]
    kind: Literal["InferenceDeployment"]
    metadata: Metadata
    spec: DeploymentSpec

    def with_name(self, name: str) -> InferenceDeployment:
        try:
            metadata = Metadata(name=name)
        except Exception as exc:  # pydantic ValidationError
            raise ConfigurationError(f"invalid deployment name override: {name!r}") from exc
        return self.model_copy(update={"metadata": metadata})

    def with_runtime_image(self, image: str) -> InferenceDeployment:
        try:
            runtime = RuntimeSpec.model_validate({**self.spec.runtime.model_dump(), "image": image})
        except Exception as exc:  # pydantic ValidationError
            details = _format_pydantic_error(exc)
            raise ConfigurationError(
                f"invalid runtime image override: {image!r}" + (f":\n{details}" if details else "")
            ) from exc
        spec = self.spec.model_copy(update={"runtime": runtime})
        return self.model_copy(update={"spec": spec})


def dump_deployment(deployment: InferenceDeployment) -> str:
    """Serialize an effective deployment, including resolved local paths."""
    return yaml.safe_dump(
        deployment.model_dump(mode="json", exclude_none=True),
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
        width=100,
    )


@dataclass(frozen=True)
class LoadedDeployment:
    path: Path
    deployment: InferenceDeployment
    raw_text: str
    config_dir: Path


def _interpolate_string(value: str, environ: Mapping[str, str], field: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in environ:
            return environ[name]
        if default is not None:
            return default
        raise ConfigurationError(
            f"environment variable ${{{name}}} referenced by {field} is not set"
        )

    return _ENV_REF_RE.sub(replace, value)


def _interpolate(value: Any, environ: Mapping[str, str], path: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        return _interpolate_string(value, environ, ".".join(path) or "<root>")
    if isinstance(value, list):
        return [
            _interpolate(item, environ, (*path, str(index))) for index, item in enumerate(value)
        ]
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            # spec.env is interpreted by Docker Compose at deploy time. Keeping
            # ${VAR} references literal avoids persisting resolved secrets.
            if path == ("spec", "env"):
                result[key] = item
            else:
                result[key] = _interpolate(item, environ, (*path, str(key)))
        return result
    return value


def _format_pydantic_error(exc: Exception) -> str:
    lines: list[str] = []
    for error in getattr(exc, "errors", lambda: [])():
        location = ".".join(str(part) for part in error.get("loc", ()))
        message = str(error.get("msg", "invalid value"))
        lines.append(f"  {location}: {message}" if location else f"  {message}")
    return "\n".join(lines)


def _resolve_path(raw: str, base_dir: Path) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _resolve_and_check(deployment: InferenceDeployment, base_dir: Path) -> InferenceDeployment:
    model = deployment.spec.model
    resolved_model = model
    if model.path is not None:
        resolved = _resolve_path(model.path, base_dir)
        resolved_model = model.model_copy(update={"path": str(resolved)})

    volumes: list[VolumeMount] = []
    for mount in deployment.spec.volumes:
        resolved_host = _resolve_path(mount.host, base_dir)
        volumes.append(mount.model_copy(update={"host": str(resolved_host)}))

    spec = deployment.spec.model_copy(update={"model": resolved_model, "volumes": volumes})
    deployment = deployment.model_copy(update={"spec": spec})

    if deployment.spec.model.source == "local":
        local = Path(deployment.spec.model.path or "")
        if not local.exists():
            raise ConfigurationError(f"model.path does not exist: {local}")
        if not local.is_dir():
            raise ConfigurationError(f"model.path must be a directory: {local}")
    for mount in deployment.spec.volumes:
        host = Path(mount.host)
        if not host.exists():
            raise ConfigurationError(f"volume host path does not exist: {host}")
    return deployment


def parse_deployment(
    data: Any,
    *,
    base_dir: Path,
    environ: Mapping[str, str] | None = None,
    field_name: str = "configuration",
) -> InferenceDeployment:
    environ = os.environ if environ is None else environ
    if not isinstance(data, dict):
        raise ConfigurationError(f"{field_name} must contain a YAML mapping at the top level")
    interpolated = _interpolate(data, environ, ())
    try:
        deployment = InferenceDeployment.model_validate(interpolated)
    except Exception as exc:  # pydantic ValidationError and subclasses
        details = _format_pydantic_error(exc)
        raise ConfigurationError(
            f"{field_name} is invalid" + (f":\n{details}" if details else "")
        ) from exc
    return _resolve_and_check(deployment, base_dir)


def load_deployment_text(
    raw_text: str,
    *,
    path: Path,
    base_dir: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> LoadedDeployment:
    """Load a saved deployment document, resolving relative paths from base_dir."""
    selected_base = (base_dir or path.parent).expanduser().resolve()
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"invalid YAML in {path}: {exc}") from exc
    deployment = parse_deployment(
        data,
        base_dir=selected_base,
        environ=environ,
        field_name=str(path),
    )
    return LoadedDeployment(
        path=path,
        deployment=deployment,
        raw_text=raw_text,
        config_dir=selected_base,
    )


def load_deployment(
    path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
) -> LoadedDeployment:
    config_path = Path(path).expanduser()
    if not config_path.exists():
        raise ConfigurationError(f"configuration file not found: {config_path}")
    if not config_path.is_file():
        raise ConfigurationError(f"configuration path is not a file: {config_path}")
    config_path = config_path.resolve()
    try:
        raw_text = config_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(f"cannot read configuration file {config_path}: {exc}") from exc
    return load_deployment_text(raw_text, path=config_path, environ=environ)
