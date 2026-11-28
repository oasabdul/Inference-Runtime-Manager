"""Read-only catalogue use cases: deployments, engines and templates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.application.context import Services
from inference_runtime_manager.domain.state import DeploymentRecord
from inference_runtime_manager.ports.resources import TemplateInfo


@dataclass(frozen=True)
class EngineInfo:
    adapter: RuntimeAdapter
    supported_engines: tuple[str, ...]
    installed_image: str | None = None
    installed_at: datetime | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.adapter.name,
            "display_name": self.adapter.display_name,
            "supported_engines": list(self.supported_engines),
            "default_image": self.adapter.default_image,
            "api_protocol": self.adapter.api_protocol,
            "docs_url": self.adapter.docs_url,
            "installed_image": self.installed_image,
            "installed_at": self.installed_at.isoformat() if self.installed_at else None,
        }


def list_deployments(services: Services) -> list[DeploymentRecord]:
    document = services.state.read_registry()
    return [document.deployments[key] for key in sorted(document.deployments)]


def list_engines(services: Services) -> list[EngineInfo]:
    installations = services.state.read_installations().engines
    infos = []
    for adapter in services.registry.all():
        installed = installations.get(adapter.name)
        infos.append(
            EngineInfo(
                adapter=adapter,
                supported_engines=services.registry.engines_for(adapter),
                installed_image=installed.image if installed else None,
                installed_at=installed.installed_at if installed else None,
            )
        )
    return infos


def list_templates(services: Services, engine: str | None = None) -> list[TemplateInfo]:
    if engine is not None:
        services.registry.get(engine)
        return list(services.templates.find(engine))
    return list(services.templates.list())
