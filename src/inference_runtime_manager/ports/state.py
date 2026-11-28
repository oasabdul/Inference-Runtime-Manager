"""State persistence port."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from inference_runtime_manager.domain.state import (
    DeploymentRecord,
    InstallationRecord,
    InstallationsDocument,
    Phase,
    RegistryDocument,
)


class StateStore(Protocol):
    @property
    def root(self) -> Path: ...

    def resolve(self, relative_path: str) -> Path:
        """Resolve a registry-relative path against the state root."""

    def read_registry(self) -> RegistryDocument:
        """Read and validate the registry; raise on corruption."""

    def get_deployment(self, name: str) -> DeploymentRecord:
        """Return one deployment or raise DeploymentNotFoundError."""

    def add_deployment(self, record: DeploymentRecord) -> None:
        """Atomically add a deployment under a registry lock."""

    def update_phase(self, name: str, phase: Phase) -> DeploymentRecord:
        """Atomically update the last-known phase."""

    def update_deployment(self, record: DeploymentRecord) -> DeploymentRecord:
        """Atomically replace a registered deployment record."""

    def remove_deployment(self, name: str) -> DeploymentRecord:
        """Remove the registry entry only; files are removed separately."""

    def read_installations(self) -> InstallationsDocument:
        """Read engine install records (empty when absent)."""

    def get_installation(self, engine: str) -> InstallationRecord | None: ...

    def record_installation(self, record: InstallationRecord) -> None:
        """Atomically record a successful pull."""

    def create_deployment_dir(self, name: str) -> Path:
        """Create an exclusive per-deployment directory."""

    def write_deployment_files(
        self,
        name: str,
        *,
        raw_config: str,
        compose_yaml: str,
        record: DeploymentRecord,
    ) -> None:
        """Write deployment.yaml, compose.yaml, metadata.json and logs/."""

    def remove_deployment_dir(self, name: str) -> None:
        """Remove only a deployment directory owned by this manager."""

    def read_deployment_config(self, name: str) -> str:
        """Return the deployment.yaml saved when the deployment was created."""

    def append_operation_log(self, name: str, event: dict[str, object]) -> None:
        """Append a redacted JSONL operation event, best effort."""
