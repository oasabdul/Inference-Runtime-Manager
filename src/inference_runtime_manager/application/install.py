"""Install use case: validate an adapter and pull its image set."""

from __future__ import annotations

from dataclasses import dataclass

from inference_runtime_manager.application.common import require_confirmation
from inference_runtime_manager.application.context import Services, require_docker
from inference_runtime_manager.domain.errors import OperationError
from inference_runtime_manager.domain.state import InstallationRecord


@dataclass(frozen=True)
class InstallOutcome:
    engine: str
    images: list[str]
    primary_image: str
    commands: list[str]
    dry_run: bool
    record: InstallationRecord | None = None


def install_engine(
    services: Services,
    engine: str,
    *,
    image: str | None = None,
    dry_run: bool = False,
    yes: bool = False,
) -> InstallOutcome:
    adapter = services.registry.get(engine)
    if image is not None:
        image = image.strip()
        if not image or any(ch.isspace() for ch in image):
            raise OperationError("--image must be a non-empty image reference without whitespace")
    images = list(adapter.install_images(image))
    if not images:
        raise OperationError(f"adapter {adapter.name} declares no installable images")
    commands = [f"docker pull {item}" for item in images]
    if dry_run:
        return InstallOutcome(
            engine=adapter.name,
            images=images,
            primary_image=image or adapter.default_image,
            commands=commands,
            dry_run=True,
        )
    require_confirmation(yes=yes, dry_run=False, action=f"pull images for {adapter.name}")
    require_docker(services)
    for item in images:
        result = services.docker.pull(item)
        if not result.ok:
            detail = (result.stderr or result.stdout).strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            raise OperationError(
                f"docker pull failed for {item} with status {result.returncode}{suffix}"
            )
    record = InstallationRecord(
        engine=adapter.name,
        image=image or adapter.default_image,
        images=images,
        installed_at=services.clock.now(),
    )
    services.state.record_installation(record)
    return InstallOutcome(
        engine=adapter.name,
        images=images,
        primary_image=record.image,
        commands=commands,
        dry_run=False,
        record=record,
    )
