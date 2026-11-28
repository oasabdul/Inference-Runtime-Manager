from __future__ import annotations

from pathlib import Path

import pytest

from inference_runtime_manager.adapters.registry import AdapterRegistry, builtin_adapters
from inference_runtime_manager.adapters.simple import SingleContainerAdapter
from inference_runtime_manager.domain.compose import ComposePlan
from inference_runtime_manager.domain.config import InferenceDeployment, load_deployment
from inference_runtime_manager.domain.errors import (
    AdapterRegistryError,
    UnsupportedEngineError,
)
from tests.conftest import PROJECT_ROOT


class DummyAdapter(SingleContainerAdapter):
    name = "dummy"
    display_name = "Dummy Engine"
    default_image = "example/dummy:1.0.0"
    api_protocol = "openai"
    requires_gpu = False
    uses_local_model_mount = False

    def container_command(self, deployment: InferenceDeployment) -> list[str]:
        return ["dummy-serve", "--port", str(self.internal_port(deployment))]


class FakeEntryPoint:
    def __init__(self, name: str, value):  # type: ignore[no-untyped-def]
        self.name = name
        self._value = value

    def load(self):  # type: ignore[no-untyped-def]
        return self._value


def test_builtins_register_all_four_adapters() -> None:
    registry = AdapterRegistry.with_builtins(load_plugins=False)
    assert registry.engine_names() == ["dynamo", "sglang", "triton", "vllm"]
    assert {adapter.name for adapter in registry.all()} == {
        "dynamo",
        "sglang",
        "triton",
        "vllm",
    }


def test_registry_get_is_case_insensitive() -> None:
    registry = AdapterRegistry.with_builtins(load_plugins=False)
    assert registry.get("VLLM").name == "vllm"


def test_registry_unknown_engine_raises() -> None:
    registry = AdapterRegistry.with_builtins(load_plugins=False)
    with pytest.raises(UnsupportedEngineError, match="available engines"):
        registry.get("ollama")


def test_duplicate_registration_raises() -> None:
    registry = AdapterRegistry.with_builtins(load_plugins=False)
    with pytest.raises(AdapterRegistryError, match="already registered"):
        registry.register(DummyAdapter())
        registry.register(DummyAdapter())


def test_duplicate_engine_raises() -> None:
    registry = AdapterRegistry()
    registry.register(DummyAdapter())

    class OtherDummy(DummyAdapter):
        name = "other-dummy"
        supported_engines = ("dummy",)

    with pytest.raises(AdapterRegistryError, match="already provided"):
        registry.register(OtherDummy())


def test_plugin_entry_point_registers_without_core_changes() -> None:
    entries = [FakeEntryPoint("dummy", DummyAdapter)]
    registry = AdapterRegistry.with_builtins(load_plugins=True, entry_points=lambda: entries)
    assert registry.get("dummy").display_name == "Dummy Engine"
    assert not registry.plugin_errors


def test_plugin_entry_point_exception_is_recorded() -> None:
    class Broken:
        name = "broken"

        def load(self):
            raise RuntimeError("plugin exploded")

    registry = AdapterRegistry.with_builtins(load_plugins=True, entry_points=lambda: [Broken()])
    assert registry.engine_names() == ["dynamo", "sglang", "triton", "vllm"]
    assert registry.plugin_errors
    assert "plugin exploded" in registry.plugin_errors[0]


def test_plugin_not_implementing_interface_is_recorded() -> None:
    registry = AdapterRegistry.with_builtins(
        load_plugins=True, entry_points=lambda: [FakeEntryPoint("bad", object())]
    )
    assert registry.plugin_errors
    assert "RuntimeAdapter" in registry.plugin_errors[0]


def test_plugin_duplicate_engine_is_recorded_not_fatal() -> None:
    class DummyVllm(DummyAdapter):
        name = "dummy-vllm"
        supported_engines = ("vllm",)

    registry = AdapterRegistry.with_builtins(
        load_plugins=True, entry_points=lambda: [FakeEntryPoint("vllm-dup", DummyVllm)]
    )
    assert "vllm" in registry.engine_names()
    assert registry.plugin_errors


def test_every_builtin_has_a_template() -> None:
    registry = AdapterRegistry.with_builtins(load_plugins=False)
    for adapter in registry.all():
        templates = list((PROJECT_ROOT / "templates" / adapter.name).glob("*.yaml"))
        assert templates, adapter.name


def test_adapter_contract_for_every_template() -> None:
    registry = AdapterRegistry.with_builtins(load_plugins=False)
    for adapter in registry.all():
        template = next((PROJECT_ROOT / "templates" / adapter.name).glob("*.yaml"))
        loaded = load_deployment(template)
        deployment = loaded.deployment
        issues = adapter.validate(deployment)
        assert not [issue for issue in issues if issue.severity.value == "error"]
        plan = adapter.render_compose(deployment, Path("/tmp/state"))
        assert isinstance(plan, ComposePlan)
        assert plan.project_name.startswith("pai-")
        assert plan.service_names
        assert plan.primary_service in plan.service_names
        assert plan.images
        assert adapter.install_images()
        assert adapter.published_ports(deployment)
        probe = adapter.probe(deployment)
        assert probe.health_path.startswith("/")
        assert adapter.default_image
        assert adapter.api_protocol
        assert deployment.spec.engine in adapter.supported_engines
        assert adapter.served_model_name(deployment)


def test_plugin_adapter_renders_through_same_interface() -> None:
    loaded = load_deployment(PROJECT_ROOT / "templates/vllm/qwen2.5-7b.yaml")
    spec = loaded.deployment.spec.model_copy(
        update={
            "engine": "dummy",
            "runtime": loaded.deployment.spec.runtime.model_copy(
                update={"image": None, "version": None}
            ),
        }
    )
    deployment = loaded.deployment.model_copy(update={"spec": spec})
    adapter = DummyAdapter()
    plan = adapter.render_compose(deployment, Path("/tmp/state"))
    assert plan.compose["services"]["runtime"]["image"] == "example/dummy:1.0.0"
    assert plan.compose["services"]["runtime"]["command"][0] == "dummy-serve"
    assert plan.health_url.endswith("/health")


def test_install_images_default_and_override() -> None:
    adapter = DummyAdapter()
    assert adapter.install_images() == ("example/dummy:1.0.0",)
    assert adapter.install_images("example/dummy:2.0.0") == ("example/dummy:2.0.0",)
    dynamo = AdapterRegistry.with_builtins(load_plugins=False).get("dynamo")
    assert "bitnamilegacy/etcd:3.6.1" in dynamo.install_images()
    assert "nats:2.11.4" in dynamo.install_images()
    assert "\n" not in "".join(builtin_adapters()[0].install_images())
