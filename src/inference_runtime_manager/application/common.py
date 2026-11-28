"""Shared application helpers."""

from __future__ import annotations

from inference_runtime_manager.domain.errors import ConfirmationRequiredError


def require_confirmation(*, yes: bool, dry_run: bool, action: str) -> None:
    if dry_run or yes:
        return
    raise ConfirmationRequiredError(f"{action} requires explicit confirmation; re-run with --yes")
