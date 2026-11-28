"""Tests that require a real NVIDIA GPU and driver.

They only query nvidia-smi and validate configuration; they do not pull images
or start containers. Skipped by default and on hosts without a GPU.
"""

from __future__ import annotations

import shutil

import pytest

from inference_runtime_manager.application.validation import validate_deployment
from inference_runtime_manager.domain.config import load_deployment
from inference_runtime_manager.infrastructure.resources import NvidiaSmiGpuProbe
from tests.conftest import PROJECT_ROOT

pytestmark = pytest.mark.gpu


@pytest.fixture(scope="module")
def gpu_available() -> None:
    if shutil.which("nvidia-smi") is None:
        pytest.skip("nvidia-smi is not installed")
    result = NvidiaSmiGpuProbe().probe()
    if not result.available:
        pytest.skip(result.error or "no NVIDIA GPU available")


def test_nvidia_smi_returns_measured_gpus(gpu_available) -> None:
    result = NvidiaSmiGpuProbe().probe()
    assert result.available
    assert result.gpus
    assert result.measured
    for gpu in result.gpus:
        assert gpu.uuid
        assert gpu.name


def test_template_validates_against_real_gpu(fake_services, gpu_available) -> None:
    from dataclasses import replace

    from inference_runtime_manager.infrastructure.resources import NvidiaSmiGpuProbe

    services = replace(fake_services, gpu=NvidiaSmiGpuProbe())
    loaded = load_deployment(PROJECT_ROOT / "templates/vllm/qwen2.5-7b.yaml")
    outcome = validate_deployment(
        loaded, services, require_gpu=loaded.deployment.spec.resources.gpu_count > 0
    )
    assert not outcome.report.has_errors
    assert any(issue.code == "model_fit_not_evaluated" for issue in outcome.report.infos)
