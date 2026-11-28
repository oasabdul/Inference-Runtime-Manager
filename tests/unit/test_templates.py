from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from inference_runtime_manager.adapters.registry import AdapterRegistry
from inference_runtime_manager.application.render import render_deployment
from inference_runtime_manager.domain.config import load_deployment
from inference_runtime_manager.infrastructure.compose import render_compose_yaml
from inference_runtime_manager.infrastructure.templates import FileTemplateCatalog
from tests.conftest import PROJECT_ROOT


def test_catalog_lists_all_engines() -> None:
    catalog = FileTemplateCatalog(PROJECT_ROOT / "templates")
    infos = list(catalog.list())
    assert {info.engine for info in infos} == {"vllm", "sglang", "triton", "dynamo"}
    assert all(info.path.is_file() for info in infos)
    assert all(info.description for info in infos)


def test_catalog_engine_filter() -> None:
    catalog = FileTemplateCatalog(PROJECT_ROOT / "templates")
    assert all(info.engine == "sglang" for info in catalog.find("sglang"))
    assert catalog.find("unknown") == []


def test_every_template_loads_renders_and_parses(fake_services) -> None:
    for info in FileTemplateCatalog(PROJECT_ROOT / "templates").list():
        loaded = load_deployment(info.path)
        adapter = fake_services.registry.get(loaded.deployment.spec.engine)
        issues = adapter.validate(loaded.deployment)
        assert not [i for i in issues if i.severity.value == "error"]
        plan = adapter.render_compose(loaded.deployment, Path("/tmp/state"))
        document = yaml.safe_load(render_compose_yaml(plan))
        assert document["name"] == plan.project_name
        assert document["services"]


def test_templates_are_pinned_to_release_tags() -> None:
    for info in FileTemplateCatalog(PROJECT_ROOT / "templates").list():
        loaded = load_deployment(info.path)
        image = loaded.deployment.spec.runtime.image
        assert image
        assert not image.endswith(":latest"), (info.name, image)
        assert loaded.deployment.spec.runtime.version


def test_triton_template_repository_exists_and_has_identity_model() -> None:
    loaded = load_deployment(PROJECT_ROOT / "templates/triton/ensemble-example.yaml")
    repository = Path(loaded.deployment.spec.model.path or "")
    assert (repository / "identity" / "config.pbtxt").is_file()
    assert (repository / "identity" / "1" / "model.py").is_file()


def test_render_use_case_writes_nothing_by_default(fake_services, tmp_path: Path) -> None:
    outcome = render_deployment(PROJECT_ROOT / "templates/vllm/qwen2.5-7b.yaml", fake_services)
    assert outcome.plan.compose["name"] == "pai-qwen-chat"
    assert not (tmp_path / "state").exists()


def test_render_use_case_rejects_adapter_errors(fake_services, tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        (PROJECT_ROOT / "templates/vllm/qwen2.5-7b.yaml")
        .read_text(encoding="utf-8")
        .replace("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct")
        .replace("revision: main", "revision: main\n    quantization: made-up"),
        encoding="utf-8",
    )
    from inference_runtime_manager.domain.errors import ValidationFailedError

    with pytest.raises(ValidationFailedError):
        render_deployment(path, fake_services)


def test_registry_can_validate_all_templates_without_core_changes() -> None:
    registry = AdapterRegistry.with_builtins(load_plugins=False)
    for adapter in registry.all():
        path = next((PROJECT_ROOT / "templates" / adapter.name).glob("*.yaml"))
        deployment = load_deployment(path).deployment
        assert adapter.validate(deployment) is not None
