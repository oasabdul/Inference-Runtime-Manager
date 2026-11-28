"""Configuration loading plus adapter resolution."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.application.context import Services
from inference_runtime_manager.domain.config import LoadedDeployment, load_deployment


def load_and_resolve(
    config_path: str | Path,
    services: Services,
    *,
    name_override: str | None = None,
) -> tuple[LoadedDeployment, RuntimeAdapter]:
    loaded = load_deployment(config_path)
    if name_override:
        loaded = replace(loaded, deployment=loaded.deployment.with_name(name_override))
    adapter = services.registry.get(loaded.deployment.spec.engine)
    return loaded, adapter
