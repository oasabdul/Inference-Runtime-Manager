from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from inference_runtime_manager.application.deploy import deploy
from inference_runtime_manager.domain.errors import (
    DeploymentConflictError,
    DockerUnavailableError,
    OperationError,
    PortConflictError,
    RegistryCorruptError,
    UnsupportedEnvironmentError,
)
from inference_runtime_manager.domain.state import PortReservation
from tests.conftest import PROJECT_ROOT


def _template(engine: str) -> str:
    return str(next((PROJECT_ROOT / "templates" / engine).glob("*.yaml")))


def test_deploy_happy_path(fake_services) -> None:
    outcome = deploy(fake_services, _template("vllm"))
    assert not outcome.dry_run
    assert outcome.health is not None
    assert outcome.health.state == "ok"
    assert outcome.health.model.state == "ready"
    assert fake_services.docker.calls == [
        "up:pai-qwen-chat",
        "ps:pai-qwen-chat",
    ]
    record = fake_services.state.get_deployment("qwen-chat")
    assert record.phase.value == "running"
    assert record.endpoint_url == "http://127.0.0.1:8000"
    directory = fake_services.state.resolve(record.state_dir)
    assert (directory / "compose.yaml").is_file()
    assert (directory / "deployment.yaml").is_file()
    assert (directory / "metadata.json").is_file()
    assert (directory / "logs" / "operations.jsonl").is_file()
    compose_text = (directory / "compose.yaml").read_text(encoding="utf-8")
    assert "${HF_TOKEN:-}" in compose_text
    assert "env://" not in compose_text
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["name"] == "qwen-chat"
    assert metadata["project_name"] == "pai-qwen-chat"


def test_deploy_does_not_pull_images(fake_services) -> None:
    deploy(fake_services, _template("vllm"))
    assert not any(call.startswith("pull:") for call in fake_services.docker.calls)


def test_deploy_dry_run_does_not_call_docker_or_write_state(fake_services) -> None:
    outcome = deploy(fake_services, _template("vllm"), dry_run=True)
    assert outcome.dry_run
    assert fake_services.docker.calls == []
    assert not (fake_services.state.root / "deployments").exists()
    assert fake_services.state.read_registry().deployments == {}
    assert fake_services.ports.calls == []
    assert any("up -d" in command for command in outcome.commands)
    assert yaml.safe_load(yaml.safe_dump(outcome.plan.compose))["name"] == "pai-qwen-chat"


def test_deploy_dry_run_does_not_need_docker(fake_services) -> None:
    fake_services.docker.fail_probe = True
    outcome = deploy(fake_services, _template("vllm"), dry_run=True)
    assert outcome.dry_run
    assert fake_services.docker.calls == []


def test_deploy_conflict_with_existing_registry(fake_services) -> None:
    deploy(fake_services, _template("vllm"))
    with pytest.raises(DeploymentConflictError, match="already exists"):
        deploy(fake_services, _template("vllm"))
    assert fake_services.docker.calls.count("up:pai-qwen-chat") == 1


def test_deploy_conflict_with_orphan_state(fake_services) -> None:
    directory = fake_services.state.root / "deployments" / "qwen-chat"
    directory.mkdir(parents=True)
    with pytest.raises(DeploymentConflictError, match="state directory"):
        deploy(fake_services, _template("vllm"))
    assert fake_services.docker.calls == []


def test_deploy_port_reserved_by_other_deployment(
    tmp_path: Path, fake_services, record_factory
) -> None:
    other = record_factory(
        "other",
        port=8000,
        endpoint_url="http://127.0.0.1:8000",
        health_url="http://127.0.0.1:8000/health",
        published_ports=[PortReservation(host="127.0.0.1", port=8000)],
    )
    fake_services.state.add_deployment(other)
    with pytest.raises(PortConflictError, match="reserved by deployment 'other'"):
        deploy(fake_services, _template("vllm"))
    assert fake_services.docker.calls == []


def test_deploy_port_in_use(fake_services) -> None:
    fake_services.ports.unavailable.add(8000)
    with pytest.raises(PortConflictError, match="already in use"):
        deploy(fake_services, _template("vllm"))
    assert fake_services.docker.calls == []


def test_deploy_missing_docker_has_no_side_effects(fake_services) -> None:
    fake_services.docker.fail_probe = True
    with pytest.raises(DockerUnavailableError):
        deploy(fake_services, _template("vllm"))
    assert not (fake_services.state.root / "deployments").exists()
    assert fake_services.state.read_registry().deployments == {}


def test_deploy_compose_failure_rolls_back(fake_services) -> None:
    fake_services.docker.fail_up = True
    with pytest.raises(OperationError, match="rollback"):
        deploy(fake_services, _template("vllm"))
    assert "down:pai-qwen-chat" in fake_services.docker.calls
    assert not (fake_services.state.root / "deployments" / "qwen-chat").exists()
    assert fake_services.state.read_registry().deployments == {}


def test_deploy_health_timeout_rolls_back(fake_services, deployment) -> None:
    fake_services.http.unavailable = True
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"]["health"].update(
            {"startup_timeout_seconds": 1, "interval_seconds": 0.1}
        ),
    )
    with pytest.raises(OperationError, match="did not become ready"):
        deploy(fake_services, str(loaded.path))
    assert "down:pai-test-deploy" in fake_services.docker.calls
    assert not (fake_services.state.root / "deployments" / "test-deploy").exists()
    assert fake_services.state.read_registry().deployments == {}


def test_deploy_model_readiness_timeout_rolls_back(fake_services, deployment) -> None:
    fake_services.http.model_ids = ["some-other-model"]
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"]["health"].update(
            {"startup_timeout_seconds": 1, "interval_seconds": 0.1}
        ),
    )
    with pytest.raises(OperationError, match="did not become ready"):
        deploy(fake_services, str(loaded.path))
    assert fake_services.state.read_registry().deployments == {}


def test_deploy_require_gpu_unavailable(fake_services, deployment) -> None:
    fake_services.gpu.available = False
    loaded = deployment("vllm")
    with pytest.raises(UnsupportedEnvironmentError, match="GPU"):
        deploy(fake_services, str(loaded.path), require_gpu=True)
    assert fake_services.docker.calls == []


def test_deploy_adapter_validation_error_blocks(fake_services, deployment) -> None:
    loaded = deployment(
        "vllm", mutate=lambda p: p["spec"]["model"].update({"quantization": "made-up"})
    )
    with pytest.raises(UnsupportedEnvironmentError, match="quantization"):
        deploy(fake_services, str(loaded.path))
    assert fake_services.docker.calls == []


def test_deploy_name_override(fake_services, deployment) -> None:
    loaded = deployment("vllm", name="original")
    outcome = deploy(fake_services, str(loaded.path), name="overridden")
    assert outcome.record.name == "overridden"
    assert fake_services.state.get_deployment("overridden").name == "overridden"
    assert fake_services.state.get_deployment("overridden").endpoint_url == "http://127.0.0.1:18000"


def test_deploy_warnings_do_not_block(fake_services, deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"]["serving"].update({"host": "0.0.0.0"}))
    outcome = deploy(fake_services, str(loaded.path))
    assert any(issue.code == "public_bind" for issue in outcome.warnings)
    assert outcome.health is not None


def test_deploy_corrupt_registry_fails_before_side_effects(fake_services) -> None:
    fake_services.state.root.mkdir(parents=True)
    (fake_services.state.root / "registry.json").write_text("{broken", encoding="utf-8")
    with pytest.raises(RegistryCorruptError):
        deploy(fake_services, _template("vllm"))
    assert fake_services.docker.calls == []
    assert (fake_services.state.root / "registry.json").read_text(encoding="utf-8") == "{broken"


def test_deploy_triton_cpu_template(fake_services) -> None:
    outcome = deploy(fake_services, _template("triton"))
    assert outcome.record.name == "triton-identity"
    assert outcome.record.gpu_count == 0
    compose = yaml.safe_load(yaml.safe_dump(outcome.plan.compose))
    assert "deploy" not in compose["services"]["runtime"]


def test_deploy_dynamo_template(fake_services) -> None:
    outcome = deploy(fake_services, _template("dynamo"))
    assert outcome.record.engine == "dynamo"
    assert outcome.record.images[-2:] == ["bitnamilegacy/etcd:3.6.1", "nats:2.11.4"]
    assert fake_services.docker.calls[0] == "up:pai-dynamo-chat"
