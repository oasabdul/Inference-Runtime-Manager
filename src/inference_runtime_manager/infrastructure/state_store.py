"""File-backed deployment registry with locking and atomic writes."""

from __future__ import annotations

import json
import os
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout
from pydantic import ValidationError

from inference_runtime_manager.domain.errors import (
    DeploymentConflictError,
    DeploymentNotFoundError,
    OperationError,
    RegistryCorruptError,
    RegistryError,
)
from inference_runtime_manager.domain.state import (
    DeploymentRecord,
    InstallationRecord,
    InstallationsDocument,
    Phase,
    RegistryDocument,
)
from inference_runtime_manager.infrastructure.atomic import atomic_write_json, atomic_write_text
from inference_runtime_manager.infrastructure.redaction import redact

_THREAD_LOCKS: dict[Path, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock(root: Path) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(root)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[root] = lock
        return lock


def _safe_name(name: str) -> str:
    if not name or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789-" for ch in name):
        raise RegistryError(f"unsafe deployment name for state path: {name!r}")
    return name


class FileStateStore:
    """State layout::

    <root>/registry.json
    <root>/installs.json
    <root>/deployments/<name>/
        compose.yaml
        deployment.yaml
        metadata.json
        logs/operations.jsonl
    """

    def __init__(self, root: Path) -> None:
        self._root = Path(root).expanduser().resolve()
        self._lock_path = self._root / "registry.lock"

    @property
    def root(self) -> Path:
        return self._root

    def resolve(self, relative_path: str) -> Path:
        candidate = (self._root / relative_path).resolve()
        if candidate != self._root and self._root not in candidate.parents:
            raise RegistryError(f"registry path escapes state root: {relative_path!r}")
        return candidate

    @contextmanager
    def _locked(self, *, create: bool = True) -> Iterator[None]:
        thread_lock = _thread_lock(self._root)
        with thread_lock:
            if create:
                self._root.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not self._root.exists():
                yield
                return
            lock = FileLock(str(self._lock_path), timeout=10.0)
            try:
                with lock:
                    yield
            except Timeout as exc:
                raise RegistryError(
                    f"timed out waiting for state lock {self._lock_path}; "
                    "another inference-runtime process may be stuck"
                ) from exc

    def _read_registry_locked(self) -> RegistryDocument:
        path = self._root / "registry.json"
        if not path.exists():
            return RegistryDocument()
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RegistryError(f"cannot read registry {path}: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RegistryCorruptError(
                f"registry {path} is not valid JSON ({exc.msg} at line {exc.lineno}). "
                "No files were changed. Restore a backup or move the file aside manually."
            ) from exc
        try:
            return RegistryDocument.model_validate(data)
        except ValidationError as exc:
            raise RegistryCorruptError(
                f"registry {path} does not match schema version 1. "
                f"Validation error: {exc.errors()[0].get('msg', 'invalid data')}. "
                "No files were changed. Restore a backup or move the file aside manually."
            ) from exc

    def _write_registry_locked(self, document: RegistryDocument) -> None:
        atomic_write_json(
            self._root / "registry.json",
            document.model_dump(mode="json"),
            mode=0o600,
        )

    def _read_installations_locked(self) -> InstallationsDocument:
        path = self._root / "installs.json"
        if not path.exists():
            return InstallationsDocument()
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise RegistryError(f"cannot read installation records {path}: {exc}") from exc
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RegistryCorruptError(
                f"installation records {path} are not valid JSON. No files were changed."
            ) from exc
        try:
            return InstallationsDocument.model_validate(data)
        except ValidationError as exc:
            raise RegistryCorruptError(
                f"installation records {path} do not match schema version 1. "
                f"Validation error: {exc.errors()[0].get('msg', 'invalid data')}. "
                "No files were changed."
            ) from exc

    def read_registry(self) -> RegistryDocument:
        if not (self._root / "registry.json").exists():
            return RegistryDocument()
        with self._locked(create=False):
            return self._read_registry_locked()

    def get_deployment(self, name: str) -> DeploymentRecord:
        document = self.read_registry()
        record = document.deployments.get(name)
        if record is None:
            raise DeploymentNotFoundError(f"deployment not found: {name}")
        return record

    def add_deployment(self, record: DeploymentRecord) -> None:
        with self._locked():
            document = self._read_registry_locked()
            if record.name in document.deployments:
                raise DeploymentConflictError(f"deployment already registered: {record.name}")
            deployments = dict(document.deployments)
            deployments[record.name] = record
            self._write_registry_locked(RegistryDocument(version=1, deployments=deployments))

    def update_phase(self, name: str, phase: Phase) -> DeploymentRecord:
        with self._locked():
            document = self._read_registry_locked()
            record = document.deployments.get(name)
            if record is None:
                raise DeploymentNotFoundError(f"deployment not found: {name}")
            updated = record.model_copy(
                update={
                    "phase": phase,
                    "updated_at": datetime.now(UTC),
                }
            )
            deployments = dict(document.deployments)
            deployments[name] = updated
            self._write_registry_locked(RegistryDocument(version=1, deployments=deployments))
            return updated

    def update_deployment(self, record: DeploymentRecord) -> DeploymentRecord:
        with self._locked():
            document = self._read_registry_locked()
            if record.name not in document.deployments:
                raise DeploymentNotFoundError(f"deployment not found: {record.name}")
            deployments = dict(document.deployments)
            deployments[record.name] = record
            self._write_registry_locked(RegistryDocument(version=1, deployments=deployments))
            return record

    def remove_deployment(self, name: str) -> DeploymentRecord:
        with self._locked():
            document = self._read_registry_locked()
            record = document.deployments.get(name)
            if record is None:
                raise DeploymentNotFoundError(f"deployment not found: {name}")
            deployments = dict(document.deployments)
            del deployments[name]
            self._write_registry_locked(RegistryDocument(version=1, deployments=deployments))
            return record

    def read_installations(self) -> InstallationsDocument:
        if not (self._root / "installs.json").exists():
            return InstallationsDocument()
        with self._locked(create=False):
            return self._read_installations_locked()

    def get_installation(self, engine: str) -> InstallationRecord | None:
        return self.read_installations().engines.get(engine)

    def record_installation(self, record: InstallationRecord) -> None:
        with self._locked():
            document = self._read_installations_locked()
            engines = dict(document.engines)
            engines[record.engine] = record
            atomic_write_json(
                self._root / "installs.json",
                InstallationsDocument(version=1, engines=engines).model_dump(mode="json"),
                mode=0o600,
            )

    def create_deployment_dir(self, name: str) -> Path:
        _safe_name(name)
        with self._locked():
            deployments_root = self._root / "deployments"
            deployments_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            target = deployments_root / name
            try:
                target.mkdir(mode=0o700)
            except FileExistsError as exc:
                raise DeploymentConflictError(
                    f"state directory already exists for deployment {name}: {target}. "
                    "Inspect or remove it manually; no files were changed."
                ) from exc
            (target / "logs").mkdir(mode=0o700)
            return target

    def write_deployment_files(
        self,
        name: str,
        *,
        raw_config: str,
        compose_yaml: str,
        record: DeploymentRecord,
    ) -> None:
        _safe_name(name)
        target = self._root / "deployments" / name
        if not target.is_dir():
            raise RegistryError(f"deployment state directory is missing: {target}")
        atomic_write_text(target / "deployment.yaml", raw_config, mode=0o600)
        atomic_write_text(target / "compose.yaml", compose_yaml, mode=0o600)
        atomic_write_json(
            target / "metadata.json",
            record.model_dump(mode="json"),
            mode=0o600,
        )
        (target / "logs").mkdir(exist_ok=True, mode=0o700)

    def read_deployment_config(self, name: str) -> str:
        _safe_name(name)
        path = self._root / "deployments" / name / "deployment.yaml"
        if not path.is_file():
            raise OperationError(
                f"deployment.yaml is missing for deployment {name}: {path}. "
                "Refusing to update state; inspect the deployment directory manually."
            )
        try:
            return path.read_text(encoding="utf-8")
        except OSError as exc:
            raise OperationError(f"cannot read deployment.yaml for {name}: {exc}") from exc

    def remove_deployment_dir(self, name: str) -> None:
        _safe_name(name)
        deployments_root = (self._root / "deployments").resolve()
        target = (deployments_root / name).resolve()
        if target.parent != deployments_root:
            raise RegistryError(f"refusing to remove unexpected path: {target}")
        if target.exists():
            shutil.rmtree(target)

    def append_operation_log(self, name: str, event: dict[str, object]) -> None:
        _safe_name(name)
        path = self._root / "deployments" / name / "logs" / "operations.jsonl"
        if not path.parent.is_dir():
            return
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            **event,
        }
        line = redact(json.dumps(payload, ensure_ascii=False, default=str)) + "\n"
        try:
            with self._locked(create=False), path.open("a", encoding="utf-8") as handle:
                handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
        except (OSError, RegistryError):
            # Operation logs are diagnostics; never fail a lifecycle action for them.
            return
