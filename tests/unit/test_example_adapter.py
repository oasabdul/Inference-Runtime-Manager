from __future__ import annotations

import sys
from pathlib import Path

import yaml

from inference_runtime_manager.adapters.registry import AdapterRegistry
from inference_runtime_manager.domain.config import load_deployment
from tests.conftest import PROJECT_ROOT

EXAMPLE_DIR = PROJECT_ROOT / "examples" / "custom-adapter"


def _load_plugin():
    if str(EXAMPLE_DIR) not in sys.path:
        sys.path.insert(0, str(EXAMPLE_DIR))
    import pai_echo_adapter

    return pai_echo_adapter


def test_example_adapter_loads_and_validates() -> None:
    plugin = _load_plugin()
    loaded = load_deployment(EXAMPLE_DIR / "echo.yaml")
    adapter = plugin.EchoAdapter()
    issues = adapter.validate(loaded.deployment)
    assert not [issue for issue in issues if issue.severity.value == "error"]
    assert any(issue.code == "example_plugin" for issue in issues)


def test_example_adapter_renders_compose() -> None:
    plugin = _load_plugin()
    loaded = load_deployment(EXAMPLE_DIR / "echo.yaml")
    plan = plugin.EchoAdapter().render_compose(loaded.deployment, Path("/tmp/state"))
    service = plan.compose["services"]["runtime"]
    assert service["image"] == "hashicorp/http-echo:1.0.0"
    assert service["ports"] == ["127.0.0.1:18080:18080"]
    assert plan.primary_service == "runtime"
    assert plan.health_url == "http://127.0.0.1:18080/"
    assert plan.metrics_url is None
    assert yaml.safe_load(yaml.safe_dump(plan.compose))["name"] == "pai-echo"


def test_example_adapter_registers_via_entry_point() -> None:
    plugin = _load_plugin()

    class EntryPoint:
        name = "echo"

        @staticmethod
        def load():
            return plugin.build_adapter

    registry = AdapterRegistry.with_builtins(load_plugins=True, entry_points=lambda: [EntryPoint()])
    assert registry.get("echo").display_name == "HTTP Echo (example plugin)"
    assert not registry.plugin_errors
