from __future__ import annotations

import pytest

from inference_runtime_manager.application.install import install_engine
from inference_runtime_manager.domain.errors import (
    ConfirmationRequiredError,
    DockerUnavailableError,
    OperationError,
    UnsupportedEngineError,
)


def test_install_dry_run_has_no_docker_or_state(fake_services) -> None:
    outcome = install_engine(fake_services, "vllm", image="vllm/vllm-openai:v0.6.3", dry_run=True)
    assert outcome.dry_run
    assert outcome.commands == ["docker pull vllm/vllm-openai:v0.6.3"]
    assert fake_services.docker.calls == []
    assert fake_services.state.read_installations().engines == {}


def test_install_requires_yes(fake_services) -> None:
    with pytest.raises(ConfirmationRequiredError, match="--yes"):
        install_engine(fake_services, "vllm", yes=False)
    assert fake_services.docker.calls == []
    assert fake_services.state.read_installations().engines == {}


def test_install_pulls_and_records(fake_services) -> None:
    outcome = install_engine(fake_services, "vllm", image="vllm/vllm-openai:v0.6.3", yes=True)
    assert outcome.dry_run is False
    assert outcome.primary_image == "vllm/vllm-openai:v0.6.3"
    assert fake_services.docker.calls == ["pull:vllm/vllm-openai:v0.6.3"]
    installed = fake_services.state.get_installation("vllm")
    assert installed is not None
    assert installed.image == "vllm/vllm-openai:v0.6.3"
    assert installed.installed_at.tzinfo is not None


def test_install_dynamo_pulls_dependency_images(fake_services) -> None:
    outcome = install_engine(fake_services, "dynamo", yes=True)
    assert outcome.images == [
        "nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1",
        "bitnamilegacy/etcd:3.6.1",
        "nats:2.11.4",
    ]
    assert fake_services.docker.calls == [f"pull:{image}" for image in outcome.images]


def test_install_pull_denied_raises_without_record(fake_services) -> None:
    fake_services.docker.pull_failures.add("vllm/vllm-openai:v0.6.3")
    with pytest.raises(OperationError, match="denied"):
        install_engine(fake_services, "vllm", image="vllm/vllm-openai:v0.6.3", yes=True)
    assert fake_services.state.get_installation("vllm") is None


def test_install_missing_docker(fake_services) -> None:
    fake_services.docker.fail_probe = True
    with pytest.raises(DockerUnavailableError):
        install_engine(fake_services, "vllm", yes=True)


def test_install_unknown_engine(fake_services) -> None:
    with pytest.raises(UnsupportedEngineError):
        install_engine(fake_services, "ollama", dry_run=True)


def test_install_invalid_image(fake_services) -> None:
    with pytest.raises(OperationError, match="image"):
        install_engine(fake_services, "vllm", image="bad image", dry_run=True)
