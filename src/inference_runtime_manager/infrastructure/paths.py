"""Default state-root resolution following the XDG Base Directory spec."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path


def default_state_root(environ: Mapping[str, str] | None = None) -> Path:
    environ = os.environ if environ is None else environ
    base = environ.get("XDG_STATE_HOME", "").strip()
    if base:
        return Path(base).expanduser() / "pai" / "runtimes"
    return Path.home() / ".local" / "state" / "pai" / "runtimes"


def resolve_state_root(
    explicit: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> Path:
    environ = os.environ if environ is None else environ
    raw = explicit
    if raw is None:
        env_value = environ.get("RUNTIME_MANAGER_STATE_DIR", "").strip()
        raw = env_value or None
    if raw is None:
        return default_state_root(environ).resolve()
    return Path(raw).expanduser().resolve()
