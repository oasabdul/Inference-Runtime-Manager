from __future__ import annotations

import json
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import inference_runtime_manager.infrastructure.atomic as atomic_module
from inference_runtime_manager.domain.errors import (
    DeploymentConflictError,
    DeploymentNotFoundError,
    OperationError,
    RegistryCorruptError,
    RegistryError,
)
from inference_runtime_manager.domain.state import (
    InstallationRecord,
    Phase,
    RegistryDocument,
)
from inference_runtime_manager.infrastructure.atomic import atomic_write_text
from inference_runtime_manager.infrastructure.state_store import FileStateStore


def test_empty_registry_is_valid(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    assert store.read_registry().deployments == {}
    assert not store.root.exists()


def test_add_get_update_remove_roundtrip(tmp_path: Path, record_factory) -> None:
    store = FileStateStore(tmp_path / "state")
    record = record_factory("one")
    store.add_deployment(record)
    assert store.get_deployment("one").name == "one"
    updated = store.update_phase("one", Phase.stopped)
    assert updated.phase is Phase.stopped
    assert store.read_registry().deployments["one"].phase is Phase.stopped
    removed = store.remove_deployment("one")
    assert removed.name == "one"
    assert store.read_registry().deployments == {}
    assert (store.root / "registry.json").stat().st_mode & 0o777 == 0o600


def test_update_deployment_record_and_read_config(tmp_path: Path, record_factory) -> None:
    store = FileStateStore(tmp_path / "state")
    record = record_factory("one")
    store.create_deployment_dir("one")
    store.write_deployment_files(
        "one",
        raw_config="apiVersion: pai/v1\nkind: InferenceDeployment\n",
        compose_yaml="name: pai-one\nservices: {}\n",
        record=record,
    )
    store.add_deployment(record)
    assert store.read_deployment_config("one").startswith("apiVersion: pai/v1")

    updated = record.model_copy(update={"image": "example/engine:v2"})
    assert store.update_deployment(updated).image == "example/engine:v2"
    assert store.get_deployment("one").image == "example/engine:v2"

    with pytest.raises(DeploymentNotFoundError):
        store.update_deployment(record_factory("missing"))
    with pytest.raises(OperationError, match="deployment.yaml is missing"):
        store.read_deployment_config("missing-dir")


def test_add_duplicate_rejected(tmp_path: Path, record_factory) -> None:
    store = FileStateStore(tmp_path / "state")
    store.add_deployment(record_factory("one"))
    with pytest.raises(DeploymentConflictError, match="already registered"):
        store.add_deployment(record_factory("one"))


def test_missing_deployment_errors(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    with pytest.raises(DeploymentNotFoundError):
        store.get_deployment("missing")
    with pytest.raises(DeploymentNotFoundError):
        store.update_phase("missing", Phase.stopped)
    with pytest.raises(DeploymentNotFoundError):
        store.remove_deployment("missing")


def test_corrupt_registry_is_not_modified(tmp_path: Path, record_factory) -> None:
    store = FileStateStore(tmp_path / "state")
    store.root.mkdir(parents=True)
    path = store.root / "registry.json"
    original = '{"version": 1, "deployments": {"broken": \n'
    path.write_text(original, encoding="utf-8")
    with pytest.raises(RegistryCorruptError, match="not valid JSON"):
        store.read_registry()
    assert path.read_text(encoding="utf-8") == original
    with pytest.raises(RegistryCorruptError):
        store.add_deployment(record_factory("two"))
    assert path.read_text(encoding="utf-8") == original


def test_invalid_registry_schema(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    store.root.mkdir(parents=True)
    (store.root / "registry.json").write_text(
        json.dumps({"version": 1, "deployments": {"broken": {"name": "broken"}}}),
        encoding="utf-8",
    )
    with pytest.raises(RegistryCorruptError, match="schema version 1"):
        store.read_registry()


def test_unsupported_registry_version(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    store.root.mkdir(parents=True)
    (store.root / "registry.json").write_text(
        json.dumps({"version": 2, "deployments": {}}), encoding="utf-8"
    )
    with pytest.raises(RegistryCorruptError):
        store.read_registry()


def test_install_records(tmp_path: Path, record_factory) -> None:
    store = FileStateStore(tmp_path / "state")
    record = InstallationRecord(
        engine="vllm",
        image="vllm/vllm-openai:v0.6.3",
        images=["vllm/vllm-openai:v0.6.3"],
        installed_at=record_factory("x").created_at,
    )
    assert store.get_installation("vllm") is None
    store.record_installation(record)
    assert store.get_installation("vllm").image == "vllm/vllm-openai:v0.6.3"
    assert (store.root / "installs.json").stat().st_mode & 0o777 == 0o600


def test_deployment_directory_and_files(tmp_path: Path, record_factory) -> None:
    store = FileStateStore(tmp_path / "state")
    record = record_factory("one")
    directory = store.create_deployment_dir("one")
    assert directory.is_dir()
    assert (directory / "logs").is_dir()
    store.write_deployment_files(
        "one",
        raw_config="apiVersion: pai/v1\nkind: InferenceDeployment\n",
        compose_yaml="name: pai-one\nservices: {}\n",
        record=record,
    )
    assert (directory / "deployment.yaml").exists()
    assert (directory / "compose.yaml").exists()
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["name"] == "one"
    store.remove_deployment_dir("one")
    assert not directory.exists()


def test_create_directory_twice_rejected(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    store.create_deployment_dir("one")
    with pytest.raises(DeploymentConflictError, match="already exists"):
        store.create_deployment_dir("one")


def test_unsafe_name_rejected(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    with pytest.raises(RegistryError, match="unsafe"):
        store.create_deployment_dir("../escape")
    with pytest.raises(RegistryError, match="unsafe"):
        store.remove_deployment_dir("Bad Name")


def test_resolve_rejects_escape(tmp_path: Path) -> None:
    store = FileStateStore(tmp_path / "state")
    with pytest.raises(RegistryError, match="escapes state root"):
        store.resolve("../outside")


def test_operation_log_redacts_secrets(tmp_path: Path, record_factory) -> None:
    store = FileStateStore(tmp_path / "state")
    store.create_deployment_dir("one")
    store.append_operation_log(
        "one",
        {
            "event": "test",
            "message": "token=supersecretvalue hf_" + "a" * 32,
        },
    )
    text = (store.root / "deployments/one/logs/operations.jsonl").read_text(encoding="utf-8")
    assert "supersecretvalue" not in text
    assert "a" * 32 not in text
    assert "***" in text


def test_atomic_write_failure_preserves_previous_content(tmp_path: Path) -> None:
    path = tmp_path / "file.json"
    path.write_text("old\n", encoding="utf-8")

    def fail_replace(src, dst):  # type: ignore[no-untyped-def]
        raise OSError("replace failed")

    original = atomic_module.os.replace
    atomic_module.os.replace = fail_replace
    try:
        with pytest.raises(OSError, match="replace failed"):
            atomic_write_text(path, "new\n")
    finally:
        atomic_module.os.replace = original
    assert path.read_text(encoding="utf-8") == "old\n"


def test_threaded_registry_updates_are_serialized(tmp_path: Path, record_factory) -> None:
    root = tmp_path / "state"
    stores = [FileStateStore(root) for _ in range(5)]

    def add(index: int) -> None:
        stores[index % len(stores)].add_deployment(record_factory(f"dep-{index}"))

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(add, range(20)))
    document = FileStateStore(root).read_registry()
    assert len(document.deployments) == 20
    assert isinstance(document, RegistryDocument)
    assert all(name in document.deployments for name in (f"dep-{i}" for i in range(20)))


def test_registry_file_is_atomic_json(tmp_path: Path, record_factory) -> None:
    store = FileStateStore(tmp_path / "state")
    store.add_deployment(record_factory("one"))
    payload = json.loads((store.root / "registry.json").read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["deployments"]["one"]["name"] == "one"
    assert stat.S_IMODE((store.root / "registry.json").stat().st_mode) == 0o600
