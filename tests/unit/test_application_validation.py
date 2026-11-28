from __future__ import annotations

import pytest

from inference_runtime_manager.application.validation import (
    ValidationOptions,
    validate_deployment,
)
from inference_runtime_manager.domain.config import load_deployment
from tests.conftest import PROJECT_ROOT


def _load(engine: str):
    return load_deployment(next((PROJECT_ROOT / "templates" / engine).glob("*.yaml")))


def test_valid_template_with_fake_gpu(fake_services) -> None:
    outcome = validate_deployment(_load("vllm"), fake_services)
    assert not outcome.report.has_errors
    assert not outcome.report.has_warnings


def test_gpu_unavailable_is_warning(fake_services, deployment) -> None:
    fake_services.gpu.available = False
    loaded = deployment("vllm")
    outcome = validate_deployment(loaded, fake_services)
    assert not outcome.report.has_errors
    assert any(issue.code == "gpu_unavailable" for issue in outcome.report.warnings)
    assert fake_services.docker.calls == []


def test_require_gpu_makes_missing_gpu_an_error(fake_services, deployment) -> None:
    fake_services.gpu.available = False
    loaded = deployment("vllm")
    outcome = validate_deployment(loaded, fake_services, ValidationOptions(require_gpu=True))
    assert outcome.report.has_errors
    assert outcome.report.unsupported
    error = next(i for i in outcome.report.errors if i.code == "gpu_required_missing")
    assert error.unsupported


def test_insufficient_gpu_count_warns(fake_services, deployment) -> None:
    fake_services.gpu.gpus = fake_services.gpu.gpus[:1]
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"]["resources"].update({"gpu_count": 2, "gpu_device_ids": None}),
    )
    outcome = validate_deployment(loaded, fake_services)
    assert any(issue.code == "gpu_insufficient" for issue in outcome.report.warnings)


def test_unknown_gpu_device_warns(fake_services, deployment) -> None:
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"]["resources"].update({"gpu_device_ids": ["GPU-nope"]}),
    )
    outcome = validate_deployment(loaded, fake_services)
    assert any(issue.code == "gpu_device_unverified" for issue in outcome.report.warnings)


def test_memory_fit_note_is_info(fake_services, deployment) -> None:
    outcome = validate_deployment(deployment("vllm"), fake_services)
    assert any(issue.code == "model_fit_not_evaluated" for issue in outcome.report.infos)


def test_image_check_success(fake_services, deployment) -> None:
    outcome = validate_deployment(
        deployment("vllm"), fake_services, ValidationOptions(check_image=True)
    )
    assert not outcome.report.has_errors
    assert any(call.startswith("manifest:") for call in fake_services.docker.calls)


def test_image_check_missing(fake_services, deployment) -> None:
    loaded = deployment("vllm")
    image = loaded.deployment.spec.runtime.image
    fake_services.docker.missing_images.add(image)
    outcome = validate_deployment(loaded, fake_services, ValidationOptions(check_image=True))
    assert outcome.report.has_errors
    assert any(issue.code == "image_not_found" for issue in outcome.report.errors)


def test_image_check_skipped_without_docker(fake_services, deployment) -> None:
    fake_services.docker.fail_probe = True
    outcome = validate_deployment(
        deployment("vllm"), fake_services, ValidationOptions(check_image=True)
    )
    assert not outcome.report.has_errors
    assert any(issue.code == "image_check_skipped" for issue in outcome.report.warnings)


def test_report_to_dict_shape(fake_services, deployment) -> None:
    fake_services.gpu.available = False
    outcome = validate_deployment(deployment("vllm"), fake_services)
    payload = outcome.report.to_dict()
    assert payload["valid"] is True
    assert payload["counts"]["warnings"] >= 1
    assert isinstance(payload["warnings"][0], dict)


def test_unknown_engine_raises(fake_services, deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"].update({"engine": "ollama"}))
    from inference_runtime_manager.domain.errors import UnsupportedEngineError

    with pytest.raises(UnsupportedEngineError):
        validate_deployment(loaded, fake_services)
