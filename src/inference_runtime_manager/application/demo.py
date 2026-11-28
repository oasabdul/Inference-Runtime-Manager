"""Deterministic end-to-end demo using fake Docker, HTTP, GPU and clock."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path

from inference_runtime_manager.adapters.registry import AdapterRegistry
from inference_runtime_manager.application.catalog import (
    list_deployments,
    list_engines,
    list_templates,
)
from inference_runtime_manager.application.context import Services
from inference_runtime_manager.application.deploy import deploy
from inference_runtime_manager.application.health import HealthChecker
from inference_runtime_manager.application.install import install_engine
from inference_runtime_manager.application.lifecycle import (
    remove_deployment,
    restart_deployment,
    stop_deployment,
)
from inference_runtime_manager.application.loading import load_and_resolve
from inference_runtime_manager.application.logs import deployment_logs
from inference_runtime_manager.application.render import render_deployment
from inference_runtime_manager.application.status import status_deployments
from inference_runtime_manager.infrastructure.fake import (
    FakeClock,
    FakeDockerRunner,
    FakeGpuProbe,
    FakeHttpClient,
    FakePortChecker,
)
from inference_runtime_manager.infrastructure.state_store import FileStateStore
from inference_runtime_manager.infrastructure.templates import FileTemplateCatalog


def demo_services(state: Path) -> Services:
    return Services(
        registry=AdapterRegistry.with_builtins(load_plugins=False),
        state=FileStateStore(state),
        docker=FakeDockerRunner(container_services=["runtime"]),
        http=FakeHttpClient(),
        clock=FakeClock(),
        ports=FakePortChecker(),
        gpu=FakeGpuProbe(count=2),
        templates=FileTemplateCatalog(),
    )


def run_demo(emit: Callable[[str], None]) -> None:
    with tempfile.TemporaryDirectory(prefix="pai-runtime-demo-") as temporary:
        services = demo_services(Path(temporary))
        emit("Deterministic demo: fake Docker runner, fake HTTP server, fake GPU probe.")
        emit("No Docker daemon, image pull, network request or NVIDIA GPU is used.")
        emit("")

        emit("[1/8] engines")
        for info in list_engines(services):
            installed_image = info.installed_image or "not installed"
            emit(
                f"  {info.adapter.name:<8} {info.adapter.display_name:<14} "
                f"{info.adapter.api_protocol:<11} {installed_image}"
            )

        templates = list_templates(services, "vllm")
        template = templates[0]
        emit("")
        emit("[2/8] templates")
        emit(f"  {template.name}  {template.path}")

        loaded, adapter = load_and_resolve(template.path, services)
        image = adapter.requested_image(loaded.deployment)
        emit("")
        emit("[3/8] install")
        installed = install_engine(services, "vllm", image=image, yes=True)
        for command in installed.commands:
            emit(f"  $ {command}")

        emit("")
        emit("[4/8] render")
        rendered = render_deployment(template.path, services)
        emit(f"  compose project: {rendered.plan.project_name}")
        emit(f"  services: {', '.join(rendered.plan.service_names)}")
        emit(f"  endpoint: {rendered.plan.endpoint_url}")
        emit(f"  warnings: {len(rendered.warnings)}")

        emit("")
        emit("[5/8] deploy")
        deployed = deploy(services, str(template.path))
        for command in deployed.commands:
            emit(f"  $ {command}")
        emit(f"  health: {deployed.health.state if deployed.health else 'unknown'}")

        emit("")
        emit("[6/8] status / health / logs")
        status = status_deployments(services, deployed.record.name)
        entry = status.entries[0]
        emit(
            f"  status: containers={entry.container_state} "
            f"health={entry.health.state} model={entry.health.model.state}"
        )
        emit(
            f"  health: {entry.health.state} "
            + "; ".join(check.detail for check in entry.health.checks)
        )
        for line in deployment_logs(services, deployed.record.name, tail=2):
            emit(f"  log | {line}")

        emit("")
        emit("[7/8] stop / restart")
        stopped = stop_deployment(services, deployed.record.name, yes=True)
        emit(f"  $ {stopped.commands[0]}")
        restarted = restart_deployment(services, deployed.record.name, yes=True)
        emit(f"  $ {restarted.commands[0]}")
        emit(f"  health after restart: {restarted.health.state if restarted.health else 'unknown'}")
        checker = HealthChecker(services)
        current = services.state.get_deployment(deployed.record.name)
        containers = services.docker.compose_ps(
            services.state.resolve(current.compose_file), current.project_name
        )
        emit(f"  post-restart health: {checker.check(current, containers).state}")

        emit("")
        emit("[8/8] remove")
        removed = remove_deployment(services, deployed.record.name, yes=True)
        for command in removed.commands:
            emit(f"  $ {command}")
        emit(f"  remaining deployments: {len(list_deployments(services))}")
        emit("")
        emit(f"demo completed (clock started {services.clock.now().isoformat()})")
