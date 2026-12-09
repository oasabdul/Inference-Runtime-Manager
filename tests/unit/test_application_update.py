from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from inference_runtime_manager.application.deploy import deploy
from inference_runtime_manager.application.update import update_deployment
from inference_runtime_manager.domain.errors import (
    ConfigurationError,
    ConfirmationRequiredError,
    DeploymentNotFoundError,
    OperationError,
)
from inference_runtime_manager.infrastructure.state_store import FileStateStore


def _deployed(services, deployment, *, name: str = "test-deploy"):
    loaded = deployment("vllm", name=name)
    deploy(services, str(loaded.path))
    services.docker.calls.clear()
    return services.state.get_deployment(name)


def _paths(store: FileStateStore, name: str) -> tuple[Path, Path]:
    return (
        store.resolve(f"deployments/{name}/compose.yaml"),
        store.resolve(f"deployments/{name}/deployment.yaml"),
    )


def test_update_success_with_image_override(fake_services, deployment) -> None:
    record = _deployed(fake_services, deployment)
    compose_file, config_file = _paths(fake_services.state, record.name)
    old_compose = compose_file.read_text(encoding="utf-8")

    outcome = update_deployment(
        fake_services,
        record.name,
        image="example/engine:v1.2.4",
        yes=True,
    )

    assert outcome.health is not None
    assert outcome.health.state == "ok"
    assert outcome.health.model.state == "ready"
    assert fake_services.docker.calls == [
        "pull:example/engine:v1.2.4",
        "up:pai-test-deploy",
        "ps:pai-test-deploy",
    ]
    updated = fake_services.state.get_deployment(record.name)
    assert updated.image == "example/engine:v1.2.4"
    assert updated.images == ["example/engine:v1.2.4"]
    assert updated.phase.value == "running"
    assert updated.created_at == record.created_at
    assert updated.source_config == record.source_config
    assert updated.published_ports == record.published_ports

    compose = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
    assert compose["services"]["runtime"]["image"] == "example/engine:v1.2.4"
    assert compose["volumes"] == {"hf-cache": {}}
    assert compose != yaml.safe_load(old_compose)
    saved = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    assert saved["spec"]["runtime"]["image"] == "example/engine:v1.2.4"
    assert saved["spec"]["model"]["source"] == "huggingface"


def test_update_without_override_keeps_current_image(fake_services, deployment) -> None:
    record = _deployed(fake_services, deployment)
    outcome = update_deployment(fake_services, record.name, yes=True)
    assert outcome.record.image == record.image
    assert fake_services.docker.calls[0] == f"pull:{record.image}"
    assert fake_services.state.get_deployment(record.name).image == record.image


def test_update_dry_run_calls_no_docker_and_writes_no_state(fake_services, deployment) -> None:
    record = _deployed(fake_services, deployment)
    compose_file, config_file = _paths(fake_services.state, record.name)
    old_compose = compose_file.read_text(encoding="utf-8")
    old_config = config_file.read_text(encoding="utf-8")

    outcome = update_deployment(
        fake_services,
        record.name,
        image="example/engine:v1.2.4",
        dry_run=True,
    )

    assert outcome.dry_run
    assert fake_services.docker.calls == []
    assert fake_services.state.get_deployment(record.name).image == record.image
    assert compose_file.read_text(encoding="utf-8") == old_compose
    assert config_file.read_text(encoding="utf-8") == old_config
    assert outcome.commands[0] == "docker pull example/engine:v1.2.4"
    assert any("up -d --remove-orphans" in command for command in outcome.commands)
    assert outcome.plan.compose["services"]["runtime"]["image"] == "example/engine:v1.2.4"


def test_update_health_failure_restores_previous_compose_and_image(
    fake_services, deployment
) -> None:
    record = _deployed(fake_services, deployment)
    compose_file, config_file = _paths(fake_services.state, record.name)
    old_compose = compose_file.read_text(encoding="utf-8")
    old_config = config_file.read_text(encoding="utf-8")
    old_log = fake_services.state.resolve(f"deployments/{record.name}/logs/operations.jsonl")
    fake_services.http.unavailable = True

    with pytest.raises(OperationError, match="rollback"):
        update_deployment(
            fake_services,
            record.name,
            image="example/engine:v1.2.4",
            yes=True,
        )

    assert compose_file.read_text(encoding="utf-8") == old_compose
    assert config_file.read_text(encoding="utf-8") == old_config
    current = fake_services.state.get_deployment(record.name)
    assert current.image == record.image
    assert fake_services.docker.calls.count("up:pai-test-deploy") == 2
    events = [
        json.loads(line)["event"] for line in old_log.read_text(encoding="utf-8").splitlines()
    ]
    assert "update_started" in events
    assert "update_failed" in events


def test_update_pull_failure_leaves_state_unchanged(fake_services, deployment) -> None:
    record = _deployed(fake_services, deployment)
    compose_file, config_file = _paths(fake_services.state, record.name)
    old_compose = compose_file.read_text(encoding="utf-8")
    old_config = config_file.read_text(encoding="utf-8")
    fake_services.docker.pull_failures.add("example/engine:v1.2.4")

    with pytest.raises(OperationError, match="deployment was not changed"):
        update_deployment(
            fake_services,
            record.name,
            image="example/engine:v1.2.4",
            yes=True,
        )

    assert fake_services.docker.calls == ["pull:example/engine:v1.2.4"]
    assert compose_file.read_text(encoding="utf-8") == old_compose
    assert config_file.read_text(encoding="utf-8") == old_config
    assert fake_services.state.get_deployment(record.name).image == record.image


def test_update_missing_compose_refuses_before_docker(fake_services, deployment) -> None:
    record = _deployed(fake_services, deployment)
    compose_file, config_file = _paths(fake_services.state, record.name)
    compose_file.unlink()
    old_config = config_file.read_text(encoding="utf-8")

    with pytest.raises(OperationError, match="compose file is missing"):
        update_deployment(
            fake_services,
            record.name,
            image="example/engine:v1.2.4",
            yes=True,
        )

    assert fake_services.docker.calls == []
    assert config_file.read_text(encoding="utf-8") == old_config
    assert fake_services.state.get_deployment(record.name).image == record.image


def test_update_unknown_deployment(fake_services) -> None:
    with pytest.raises(DeploymentNotFoundError):
        update_deployment(fake_services, "missing", dry_run=True)
    assert fake_services.docker.calls == []


def test_update_requires_yes(fake_services, deployment) -> None:
    record = _deployed(fake_services, deployment)
    with pytest.raises(ConfirmationRequiredError, match="--yes"):
        update_deployment(fake_services, record.name, image="example/engine:v1.2.4")
    assert fake_services.docker.calls == []


def test_update_rejects_invalid_image_override(fake_services, deployment) -> None:
    record = _deployed(fake_services, deployment)
    with pytest.raises(ConfigurationError, match="image override"):
        update_deployment(fake_services, record.name, image="bad image", dry_run=True)
    assert fake_services.docker.calls == []
