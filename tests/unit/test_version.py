from __future__ import annotations

import tomllib
from pathlib import Path

from inference_runtime_manager import __version__

ROOT = Path(__file__).resolve().parents[2]


def test_versions_are_consistent() -> None:
    version_file = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert version_file == "0.1.0"
    assert pyproject["project"]["version"] == version_file
    assert __version__ == version_file


def test_required_documentation_exists() -> None:
    for relative in (
        "README.md",
        "LICENSE",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
        "SECURITY.md",
        "docs/installation.md",
        "docs/configuration.md",
        "docs/architecture.md",
        "docs/usage.md",
        "docs/troubleshooting.md",
        "docs/development.md",
        "docs/testing.md",
        "docs/security.md",
        "docs/adapters.md",
    ):
        assert (ROOT / relative).is_file(), relative


def test_readme_has_required_sections() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for heading in (
        "## overview",
        "## features",
        "## architecture",
        "## quick start",
        "## installation",
        "## configuration",
        "## usage",
        "## integration",
        "## testing",
        "## troubleshooting",
        "## security",
        "## contributing",
        "## licence",
    ):
        assert heading in text, heading
