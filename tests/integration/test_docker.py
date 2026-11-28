"""Integration tests that require a real Docker daemon.

They validate rendered Compose files with ``docker compose config`` and never
pull images or start containers.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from inference_runtime_manager.application.render import render_deployment
from inference_runtime_manager.infrastructure.compose import render_compose_yaml
from tests.conftest import PROJECT_ROOT

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def docker_environment() -> dict[str, str]:
    if shutil.which("docker") is None:
        pytest.skip("docker CLI is not installed")
    version = subprocess.run(
        ["docker", "compose", "version", "--short"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if version.returncode != 0:
        pytest.skip("docker compose v2 is not available")
    daemon = subprocess.run(
        ["docker", "version", "--format", "{{.Server.Version}}"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if daemon.returncode != 0:
        pytest.skip("docker daemon is not running")
    return {"compose_version": version.stdout.strip(), "server": daemon.stdout.strip()}


def test_compose_config_accepts_every_rendered_template(
    docker_environment, fake_services, tmp_path: Path
) -> None:
    for template in sorted((PROJECT_ROOT / "templates").glob("*/*.yaml")):
        outcome = render_deployment(template, fake_services)
        compose_file = tmp_path / f"{template.parent.name}-{template.stem}.yaml"
        compose_file.write_text(render_compose_yaml(outcome.plan), encoding="utf-8")
        env = dict(os.environ)
        env["HF_TOKEN"] = ""
        result = subprocess.run(
            ["docker", "compose", "-f", str(compose_file), "config", "--quiet"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=env,
        )
        assert result.returncode == 0, (
            template,
            result.stderr,
            result.stdout,
        )
        document = yaml.safe_load(compose_file.read_text(encoding="utf-8"))
        assert document["services"]


def test_real_docker_runner_probe(docker_environment) -> None:
    from inference_runtime_manager.infrastructure.docker import SubprocessDockerRunner

    environment = SubprocessDockerRunner().probe()
    assert environment.available
    assert environment.compose_version
    assert environment.daemon_available
