"""HTTP and container health checks."""

from __future__ import annotations

import json
import os
from typing import Literal
from urllib.parse import quote

from inference_runtime_manager.application.context import Services
from inference_runtime_manager.domain.paths import join_url
from inference_runtime_manager.domain.state import (
    CheckResult,
    ContainerInfo,
    DeploymentRecord,
    HealthStatus,
    ModelStatus,
    ProbeKind,
)
from inference_runtime_manager.ports.http import HttpRequestError


class HealthChecker:
    def __init__(self, services: Services) -> None:
        self._services = services

    def check(
        self,
        record: DeploymentRecord,
        containers: list[ContainerInfo] | None = None,
    ) -> HealthStatus:
        checks: list[CheckResult] = []
        container_check = self._container_check(containers)
        if container_check is not None:
            checks.append(container_check)
        headers = self._headers(record)
        checks.append(self._health_check(record, headers))
        model, model_check = self._model_check(record, headers)
        if model_check is not None:
            checks.append(model_check)
        states = [check.state for check in checks]
        if "error" in states:
            overall = "error"
        elif "warning" in states:
            overall = "warning"
        elif states and all(state == "ok" for state in states):
            overall = "ok"
        else:
            overall = "unknown"
        detail = "; ".join(
            f"{check.name}: {check.state}" for check in checks if check.state != "ok"
        )
        if not detail:
            detail = "all checks passed"
        return HealthStatus(state=overall, checks=checks, model=model, detail=detail)

    @staticmethod
    def _container_check(containers: list[ContainerInfo] | None) -> CheckResult | None:
        if containers is None:
            return None
        if not containers:
            return CheckResult(
                name="containers",
                state="error",
                detail="Docker Compose reported no containers for this project",
            )
        running = [container for container in containers if container.running]
        unhealthy = [
            container for container in containers if container.health.lower() == "unhealthy"
        ]
        starting = [container for container in containers if container.health.lower() == "starting"]
        if not running:
            return CheckResult(
                name="containers",
                state="error",
                detail=f"none of {len(containers)} container(s) are running",
            )
        if unhealthy:
            names = ", ".join(container.name or container.service for container in unhealthy)
            return CheckResult(
                name="containers",
                state="error",
                detail=f"container healthcheck failing: {names}",
            )
        if len(running) != len(containers):
            return CheckResult(
                name="containers",
                state="error",
                detail=f"{len(containers) - len(running)} of {len(containers)} "
                "container(s) are not running",
            )
        if starting:
            return CheckResult(
                name="containers",
                state="warning",
                detail="container healthchecks are still starting",
            )
        return CheckResult(
            name="containers",
            state="ok",
            detail=f"{len(containers)} container(s) running",
        )

    @staticmethod
    def _headers(record: DeploymentRecord) -> dict[str, str] | None:
        env_name = record.probe.api_key_env
        if not env_name:
            return None
        token = os.environ.get(env_name)
        if not token:
            return None
        return {"Authorization": f"Bearer {token}"}

    def _health_check(
        self, record: DeploymentRecord, headers: dict[str, str] | None
    ) -> CheckResult:
        expected = record.probe.health_expected_status
        try:
            response = self._services.http.get(
                record.health_url,
                timeout=record.probe.timeout_seconds,
                headers=headers,
            )
        except HttpRequestError as exc:
            return CheckResult(
                name="health",
                state="error",
                detail=str(exc),
                url=record.health_url,
            )
        if response.status_code == expected:
            state = "ok"
        elif 500 <= response.status_code <= 599:
            state = "error"
        elif 300 <= response.status_code <= 499:
            state = "warning"
        else:
            state = "warning"
        return CheckResult(
            name="health",
            state=state,
            detail=f"HTTP {response.status_code} (expected {expected})",
            url=record.health_url,
            latency_ms=response.elapsed_ms,
        )

    def _model_check(
        self,
        record: DeploymentRecord,
        headers: dict[str, str] | None,
    ) -> tuple[ModelStatus, CheckResult | None]:
        probe = record.probe.model_probe
        if probe.kind is ProbeKind.none:
            return (
                ModelStatus(
                    state="unknown",
                    detail="adapter does not expose a model-readiness probe",
                ),
                None,
            )
        if probe.path is None:
            return ModelStatus(state="unknown", detail="model probe path is missing"), None
        expected = probe.expected
        path = probe.path.replace("{model}", quote(expected or "", safe=""))
        url = join_url(record.endpoint_url, path)
        if record.probe.api_key_env and not os.environ.get(record.probe.api_key_env):
            return (
                ModelStatus(
                    state="unknown",
                    detail=f"api key environment variable {record.probe.api_key_env} is not set",
                ),
                CheckResult(
                    name="model",
                    state="warning",
                    detail="readiness check skipped: API key environment variable is unset",
                    url=url,
                ),
            )
        try:
            response = self._services.http.get(
                url, timeout=record.probe.timeout_seconds, headers=headers
            )
        except HttpRequestError as exc:
            return (
                ModelStatus(state="not_ready", detail=str(exc)),
                CheckResult(name="model", state="warning", detail=str(exc), url=url),
            )
        if probe.kind is ProbeKind.triton_ready:
            if response.status_code == 200:
                model = ModelStatus(state="ready", detail=f"Triton model {expected!r} is ready")
                check = CheckResult(
                    name="model",
                    state="ok",
                    detail=model.detail,
                    url=url,
                    latency_ms=response.elapsed_ms,
                )
            elif response.status_code == 404:
                model = ModelStatus(
                    state="not_ready", detail=f"Triton model {expected!r} is not ready"
                )
                check = CheckResult(
                    name="model",
                    state="warning",
                    detail=model.detail,
                    url=url,
                    latency_ms=response.elapsed_ms,
                )
            elif 500 <= response.status_code <= 599:
                model = ModelStatus(
                    state="error", detail=f"Triton readiness returned HTTP {response.status_code}"
                )
                check = CheckResult(
                    name="model",
                    state="error",
                    detail=model.detail,
                    url=url,
                    latency_ms=response.elapsed_ms,
                )
            else:
                model = ModelStatus(
                    state="not_ready",
                    detail=f"Triton readiness returned HTTP {response.status_code}",
                )
                check = CheckResult(
                    name="model",
                    state="warning",
                    detail=model.detail,
                    url=url,
                    latency_ms=response.elapsed_ms,
                )
            return model, check

        # OpenAI-compatible /v1/models
        if response.status_code != 200:
            if 500 <= response.status_code <= 599:
                check_state: Literal["error", "warning"] = "error"
                model_state: Literal["error", "not_ready"] = "error"
            else:
                check_state = "warning"
                model_state = "not_ready"
            detail = f"GET /v1/models returned HTTP {response.status_code}"
            return (
                ModelStatus(state=model_state, detail=detail),
                CheckResult(
                    name="model",
                    state=check_state,
                    detail=detail,
                    url=url,
                    latency_ms=response.elapsed_ms,
                ),
            )
        try:
            payload = json.loads(response.text)
            entries = payload.get("data", [])
            ids = [
                str(item.get("id"))
                for item in entries
                if isinstance(item, dict) and item.get("id") is not None
            ]
        except (json.JSONDecodeError, AttributeError, TypeError):
            detail = "malformed JSON from /v1/models"
            return (
                ModelStatus(state="not_ready", detail=detail),
                CheckResult(
                    name="model",
                    state="warning",
                    detail=detail,
                    url=url,
                    latency_ms=response.elapsed_ms,
                ),
            )
        if expected is None or expected in ids:
            detail = (
                f"served model {expected!r} is present" if expected else "model list is non-empty"
            )
            if expected is None and not ids:
                return (
                    ModelStatus(state="not_ready", detail="model list is empty"),
                    CheckResult(
                        name="model", state="warning", detail="model list is empty", url=url
                    ),
                )
            return (
                ModelStatus(state="ready", detail=detail),
                CheckResult(
                    name="model",
                    state="ok",
                    detail=detail,
                    url=url,
                    latency_ms=response.elapsed_ms,
                ),
            )
        detail = f"served model {expected!r} is not listed; available: " + (
            ", ".join(ids) if ids else "<none>"
        )
        return (
            ModelStatus(state="not_ready", detail=detail),
            CheckResult(name="model", state="warning", detail=detail, url=url),
        )
