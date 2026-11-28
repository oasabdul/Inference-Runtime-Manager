"""Render use case and artifact writing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.application.context import Services
from inference_runtime_manager.application.loading import load_and_resolve
from inference_runtime_manager.domain.compose import ComposePlan
from inference_runtime_manager.domain.config import LoadedDeployment
from inference_runtime_manager.domain.errors import ValidationFailedError
from inference_runtime_manager.domain.validation import ValidationIssue
from inference_runtime_manager.infrastructure.atomic import atomic_write_json, atomic_write_text
from inference_runtime_manager.infrastructure.compose import render_compose_yaml


@dataclass(frozen=True)
class RenderOutcome:
    loaded: LoadedDeployment
    adapter: RuntimeAdapter
    plan: ComposePlan
    compose_yaml: str
    warnings: list[ValidationIssue]


def render_deployment(
    config_path: str | Path,
    services: Services,
    *,
    name_override: str | None = None,
) -> RenderOutcome:
    loaded, adapter = load_and_resolve(config_path, services, name_override=name_override)
    issues = adapter.validate(loaded.deployment)
    errors = [issue for issue in issues if issue.severity.value == "error"]
    if errors:
        detail = "; ".join(f"{issue.code}: {issue.message}" for issue in errors)
        raise ValidationFailedError(
            f"configuration failed adapter validation: {detail}",
            issues=list(issues),
        )
    warnings = [issue for issue in issues if issue.severity.value == "warning"]
    state_dir = services.state.root / "deployments" / loaded.deployment.metadata.name
    plan = adapter.render_compose(loaded.deployment, state_dir)
    return RenderOutcome(
        loaded=loaded,
        adapter=adapter,
        plan=plan,
        compose_yaml=render_compose_yaml(plan),
        warnings=warnings,
    )


def render_metadata(outcome: RenderOutcome) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": outcome.loaded.deployment.metadata.name,
        "engine": outcome.loaded.deployment.spec.engine,
        "adapter": outcome.adapter.name,
        "api_protocol": outcome.adapter.api_protocol,
        "project_name": outcome.plan.project_name,
        "endpoint_url": outcome.plan.endpoint_url,
        "health_url": outcome.plan.health_url,
        "metrics_url": outcome.plan.metrics_url,
        "images": list(outcome.plan.images),
        "services": list(outcome.plan.service_names),
        "notes": list(outcome.plan.notes),
    }


def write_render_artifacts(outcome: RenderOutcome, output: Path) -> list[Path]:
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output / "deployment.yaml", outcome.loaded.raw_text, mode=0o600)
    atomic_write_text(output / "compose.yaml", outcome.compose_yaml, mode=0o600)
    atomic_write_json(output / "metadata.json", render_metadata(outcome), mode=0o600)
    return [output / "deployment.yaml", output / "compose.yaml", output / "metadata.json"]
