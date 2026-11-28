"""Exception hierarchy shared by the runtime manager.

The domain layer deliberately does not know about process exit codes; the CLI
maps these exception types to the exit codes documented in the README.
"""

from __future__ import annotations


class RuntimeManagerError(Exception):
    """Base class for all expected runtime-manager failures."""


class ConfigurationError(RuntimeManagerError):
    """A configuration file is missing, malformed or semantically invalid."""


class ValidationFailedError(RuntimeManagerError):
    """One or more validation issues prevent an operation."""

    def __init__(self, message: str, issues: list[object] | None = None) -> None:
        super().__init__(message)
        self.issues = issues or []


class UnsupportedEngineError(RuntimeManagerError):
    """The requested engine has no registered adapter."""


class AdapterRegistryError(RuntimeManagerError):
    """An adapter could not be registered or loaded."""


class UnsupportedEnvironmentError(RuntimeManagerError):
    """The host lacks a required capability (for example Docker or a GPU)."""


class DeploymentNotFoundError(RuntimeManagerError):
    """The named deployment is not present in the registry."""


class DeploymentConflictError(RuntimeManagerError):
    """A deployment with the same name or state directory already exists."""


class PortConflictError(RuntimeManagerError):
    """A required host port is already in use or reserved by another deployment."""


class RemovalRefusedError(RuntimeManagerError):
    """Removing a deployment would affect another deployment's resources."""


class OperationError(RuntimeManagerError):
    """A lifecycle operation failed."""


class RegistryError(RuntimeManagerError):
    """The state registry could not be read or written."""


class RegistryCorruptError(RegistryError):
    """The registry exists but is not valid JSON for a supported schema."""


class DockerUnavailableError(UnsupportedEnvironmentError):
    """Docker CLI, Docker Compose v2, or the Docker daemon is unavailable."""


class DockerCommandError(OperationError):
    """A Docker subprocess failed."""

    def __init__(self, message: str, *, command: tuple[str, ...] = (), stderr: str = "") -> None:
        super().__init__(message)
        self.command = command
        self.stderr = stderr


class TemplateNotFoundError(RuntimeManagerError):
    """A requested template or template directory does not exist."""


class ConfirmationRequiredError(RuntimeManagerError):
    """A destructive command was invoked without the required --yes flag."""
