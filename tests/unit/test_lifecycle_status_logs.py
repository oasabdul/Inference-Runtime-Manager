from __future__ import annotations

import pytest

from inference_runtime_manager.application.deploy import deploy
from inference_runtime_manager.application.lifecycle import (
    remove_deployment,
    restart_deployment,
    stop_deployment,
)
from inference_runtime_manager.application.logs import deployment_logs
from inference_runtime_manager.application.status import status_deployments
from inference_runtime_manager.domain.errors import (
    ConfirmationRequiredError,
    DeploymentNotFoundError,
    DockerUnavailableError,
    OperationError,
    RemovalRefusedError,
)
from tests.conftest import PROJECT_ROOT


def _template() -> str:
    return str(PROJECT_ROOT / "templates/vllm/qwen2.5-7b.yaml")


def _deployed(fake_services):
    outcome = deploy(fake_services, _template())
    fake_services.docker.calls.clear()
    return outcome.record


def _write_record(store, record) -> None:  # type: ignore[no-untyped-def]
    store.create_deployment_dir(record.name)
    store.write_deployment_files(
        record.name,
        raw_config="apiVersion: pai/v1\nkind: InferenceDeployment\n",
        compose_yaml=f"name: {record.project_name}\nservices: {{}}\n",
        record=record,
    )
    store.add_deployment(record)


def test_stop_dry_run_no_docker(fake_services) -> None:
    record = _deployed(fake_services)
    outcome = stop_deployment(fake_services, record.name, dry_run=True)
    assert outcome.dry_run
    assert fake_services.docker.calls == []
    assert fake_services.state.get_deployment(record.name).phase.value == "running"


def test_stop_requires_yes(fake_services) -> None:
    record = _deployed(fake_services)
    with pytest.raises(ConfirmationRequiredError, match="--yes"):
        stop_deployment(fake_services, record.name, yes=False)
    assert fake_services.docker.calls == []


def test_stop_success(fake_services) -> None:
    record = _deployed(fake_services)
    outcome = stop_deployment(fake_services, record.name, yes=True)
    assert outcome.result is not None
    assert fake_services.docker.calls == [f"stop:{record.project_name}"]
    assert fake_services.state.get_deployment(record.name).phase.value == "stopped"
    assert not fake_services.docker.running


def test_restart_success(fake_services) -> None:
    record = _deployed(fake_services)
    fake_services.docker.running = False
    outcome = restart_deployment(fake_services, record.name, yes=True)
    assert outcome.health is not None
    assert outcome.health.state == "ok"
    assert fake_services.docker.calls[0] == f"restart:{record.project_name}"
    assert fake_services.state.get_deployment(record.name).phase.value == "running"


def test_restart_health_failure_marks_unknown(fake_services) -> None:
    record = _deployed(fake_services)
    fake_services.http.unavailable = True
    with pytest.raises(OperationError, match="did not become ready"):
        restart_deployment(fake_services, record.name, yes=True)
    assert fake_services.state.get_deployment(record.name).phase.value == "unknown"


def test_restart_requires_yes(fake_services) -> None:
    record = _deployed(fake_services)
    with pytest.raises(ConfirmationRequiredError):
        restart_deployment(fake_services, record.name)


def test_remove_dry_run_no_docker(fake_services) -> None:
    record = _deployed(fake_services)
    outcome = remove_deployment(fake_services, record.name, dry_run=True)
    assert outcome.dry_run
    assert fake_services.docker.calls == []
    assert fake_services.state.resolve(record.state_dir).is_dir()


def test_remove_requires_yes(fake_services) -> None:
    record = _deployed(fake_services)
    with pytest.raises(ConfirmationRequiredError):
        remove_deployment(fake_services, record.name)


def test_remove_success(fake_services) -> None:
    record = _deployed(fake_services)
    outcome = remove_deployment(fake_services, record.name, yes=True)
    assert outcome.result is not None
    assert fake_services.docker.calls == [f"down:{record.project_name}"]
    with pytest.raises(DeploymentNotFoundError):
        fake_services.state.get_deployment(record.name)
    assert not fake_services.state.resolve(record.state_dir).exists()


def test_remove_keep_state(fake_services) -> None:
    record = _deployed(fake_services)
    remove_deployment(fake_services, record.name, yes=True, keep_state=True)
    with pytest.raises(DeploymentNotFoundError):
        fake_services.state.get_deployment(record.name)
    assert fake_services.state.resolve(record.state_dir).is_dir()


def test_remove_refuses_shared_port(fake_services, record_factory) -> None:
    first = record_factory("first")
    second = record_factory("second", published_ports=[{"host": "127.0.0.1", "port": 18000}])
    _write_record(fake_services.state, first)
    _write_record(fake_services.state, second)
    with pytest.raises(RemovalRefusedError, match="port"):
        remove_deployment(fake_services, "first", yes=True)
    assert fake_services.state.get_deployment("first").name == "first"


def test_remove_refuses_shared_model_cache(fake_services, record_factory) -> None:
    first = record_factory("first", model_cache_path="/cache/model")
    second = record_factory("second", model_cache_path="/cache/model")
    _write_record(fake_services.state, first)
    _write_record(fake_services.state, second)
    with pytest.raises(RemovalRefusedError, match="model cache"):
        remove_deployment(fake_services, "first", yes=True)


def test_remove_missing_compose_refuses(fake_services, record_factory) -> None:
    record = record_factory("missing")
    fake_services.state.add_deployment(record)
    with pytest.raises(OperationError, match="compose file is missing"):
        remove_deployment(fake_services, "missing", yes=True)
    assert fake_services.state.get_deployment("missing").name == "missing"


def test_remove_down_failure_keeps_registry(fake_services) -> None:
    record = _deployed(fake_services)
    fake_services.docker.fail_down = True
    with pytest.raises(OperationError):
        remove_deployment(fake_services, record.name, yes=True)
    assert fake_services.state.get_deployment(record.name).name == record.name


def test_unknown_deployment(fake_services) -> None:
    with pytest.raises(DeploymentNotFoundError):
        stop_deployment(fake_services, "missing", dry_run=True)
    with pytest.raises(DeploymentNotFoundError):
        remove_deployment(fake_services, "missing", dry_run=True)


def test_logs_tail_and_redaction(fake_services) -> None:
    record = _deployed(fake_services)
    fake_services.docker.log_lines = [
        "line one",
        "line two token=secretvalue",
        "line three",
    ]
    lines = list(deployment_logs(fake_services, record.name, tail=2))
    assert lines == ["line two token=***", "line three"]
    assert "secretvalue" not in "\n".join(lines)


def test_logs_missing_tail_validation(fake_services) -> None:
    record = _deployed(fake_services)
    with pytest.raises(OperationError, match="--tail"):
        list(deployment_logs(fake_services, record.name, tail=-1))


def test_logs_missing_deployment(fake_services) -> None:
    with pytest.raises(DeploymentNotFoundError):
        list(deployment_logs(fake_services, "missing"))


def test_logs_missing_compose(fake_services, record_factory) -> None:
    record = record_factory("missing")
    fake_services.state.add_deployment(record)
    with pytest.raises(OperationError, match="compose file is missing"):
        list(deployment_logs(fake_services, "missing"))


def test_status_empty_does_not_probe_docker(fake_services) -> None:
    outcome = status_deployments(fake_services)
    assert outcome.entries == []
    assert fake_services.docker.calls == []


def test_status_healthy_deployment(fake_services) -> None:
    record = _deployed(fake_services)
    outcome = status_deployments(fake_services, record.name)
    entry = outcome.entries[0]
    assert entry.container_state == "running"
    assert entry.health.state == "ok"
    assert entry.health.model.state == "ready"
    assert entry.restart_count == 0
    assert entry.error is None
    assert not outcome.had_runtime_error


def test_status_stopped_deployment(fake_services) -> None:
    record = _deployed(fake_services)
    stop_deployment(fake_services, record.name, yes=True)
    outcome = status_deployments(fake_services, record.name)
    entry = outcome.entries[0]
    assert entry.container_state == "stopped"
    assert entry.health.state == "error"


def test_status_recent_errors_are_redacted(fake_services) -> None:
    record = _deployed(fake_services)
    fake_services.docker.log_lines = [
        "runtime | ERROR failed request with api_key=secretvalue",
        "runtime | startup failed",
    ]
    outcome = status_deployments(fake_services, record.name)
    entry = outcome.entries[0]
    assert entry.recent_errors
    assert "secretvalue" not in "\n".join(entry.recent_errors)


def test_status_unknown_deployment(fake_services) -> None:
    with pytest.raises(DeploymentNotFoundError):
        status_deployments(fake_services, "missing")


def test_status_docker_unavailable_with_record(fake_services, record_factory) -> None:
    record = record_factory("one")
    _write_record(fake_services.state, record)
    fake_services.docker.fail_probe = True
    with pytest.raises(DockerUnavailableError):
        status_deployments(fake_services)


def test_status_missing_compose(fake_services, record_factory) -> None:
    record = record_factory("one")
    fake_services.state.add_deployment(record)
    outcome = status_deployments(fake_services)
    assert outcome.entries[0].error is not None
    assert outcome.had_runtime_error
