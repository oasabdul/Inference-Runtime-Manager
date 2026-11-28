from __future__ import annotations

from pathlib import Path

from inference_runtime_manager.adapters.dynamo import DynamoAdapter
from inference_runtime_manager.adapters.sglang import SglangAdapter
from inference_runtime_manager.adapters.triton import TritonAdapter
from inference_runtime_manager.adapters.vllm import VllmAdapter
from inference_runtime_manager.domain.config import load_deployment
from inference_runtime_manager.domain.validation import Severity
from tests.conftest import PROJECT_ROOT


def _codes(issues) -> set[str]:
    return {issue.code for issue in issues}


def test_template_validations_have_no_errors(fake_services) -> None:
    for engine in ("vllm", "sglang", "triton", "dynamo"):
        path = next((PROJECT_ROOT / "templates" / engine).glob("*.yaml"))
        loaded = load_deployment(path)
        adapter = fake_services.registry.get(engine)
        issues = adapter.validate(loaded.deployment)
        errors = [i for i in issues if i.severity is Severity.error]
        assert not errors, (engine, errors)
        assert not [i for i in issues if i.severity is Severity.warning]


def test_adapter_mismatch_is_an_error(deployment) -> None:
    loaded = deployment("sglang")
    issues = VllmAdapter().validate(loaded.deployment)
    assert "engine_mismatch" in _codes(issues)


def test_vllm_pinned_image_has_no_mutable_warning(deployment) -> None:
    loaded = deployment("vllm")
    issues = VllmAdapter().validate(loaded.deployment)
    assert "mutable_image" not in _codes(issues)


def test_default_latest_image_warns(deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"]["runtime"].pop("image"))
    issues = VllmAdapter().validate(loaded.deployment)
    assert "mutable_image" in _codes(issues)


def test_digest_image_is_treated_as_pinned(deployment) -> None:
    def mutate(payload):
        payload["spec"]["runtime"]["image"] = "example/engine@sha256:" + "a" * 64
        payload["spec"]["runtime"].pop("version", None)

    loaded = deployment("vllm", mutate=mutate)
    issues = VllmAdapter().validate(loaded.deployment)
    assert "mutable_image" not in _codes(issues)


def test_version_mismatch_warns(deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"]["runtime"].update({"version": "9.9.9"}))
    issues = VllmAdapter().validate(loaded.deployment)
    assert "image_version_mismatch" in _codes(issues)


def test_vllm_supported_quantization(deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"]["model"].update({"quantization": "awq"}))
    issues = VllmAdapter().validate(loaded.deployment)
    assert "quantization_unsupported" not in _codes(issues)


def test_vllm_unsupported_quantization(deployment) -> None:
    loaded = deployment(
        "vllm", mutate=lambda p: p["spec"]["model"].update({"quantization": "made-up"})
    )
    issues = VllmAdapter().validate(loaded.deployment)
    assert "quantization_unsupported" in _codes(issues)


def test_sglang_quantization_allowlist(deployment) -> None:
    loaded = deployment(
        "sglang", mutate=lambda p: p["spec"]["model"].update({"quantization": "fp8"})
    )
    assert "quantization_unsupported" not in _codes(SglangAdapter().validate(loaded.deployment))
    loaded = deployment(
        "sglang",
        name="sglang-bad",
        mutate=lambda p: p["spec"]["model"].update({"quantization": "awq_marlin"}),
    )
    assert "quantization_unsupported" not in _codes(SglangAdapter().validate(loaded.deployment))
    loaded = deployment(
        "sglang",
        name="sglang-bad2",
        mutate=lambda p: p["spec"]["model"].update({"quantization": "compressed-tensors"}),
    )
    assert "quantization_unsupported" in _codes(SglangAdapter().validate(loaded.deployment))


def test_sglang_revision_warns(deployment) -> None:
    loaded = deployment("sglang", mutate=lambda p: p["spec"]["model"].update({"revision": "main"}))
    issues = SglangAdapter().validate(loaded.deployment)
    assert "revision_not_supported" in _codes(issues)


def test_sglang_pipeline_parallel_rejected(deployment) -> None:
    def mutate(payload):
        payload["spec"]["resources"].update({"gpu_count": 2, "pipeline_parallel_size": 2})
        payload["spec"]["resources"].pop("gpu_device_ids", None)

    loaded = deployment("sglang", mutate=mutate)
    issues = SglangAdapter().validate(loaded.deployment)
    assert "pipeline_parallel_unsupported" in _codes(issues)


def test_triton_rejects_huggingface_source(deployment) -> None:
    def mutate(payload):
        payload["spec"]["model"] = {
            "id": "example/model",
            "source": "huggingface",
        }

    loaded = deployment("triton", mutate=mutate)
    issues = TritonAdapter().validate(loaded.deployment)
    assert "triton_model_repository_required" in _codes(issues)


def test_triton_rejects_quantization(deployment) -> None:
    loaded = deployment(
        "triton", mutate=lambda p: p["spec"]["model"].update({"quantization": "fp8"})
    )
    issues = TritonAdapter().validate(loaded.deployment)
    assert "quantization_unsupported" in _codes(issues)


def test_triton_rejects_tensor_parallelism(deployment) -> None:
    def mutate(payload):
        payload["spec"]["resources"].update({"gpu_count": 2, "tensor_parallel_size": 2})
        payload["spec"]["resources"].pop("gpu_device_ids", None)

    loaded = deployment("triton", mutate=mutate)
    issues = TritonAdapter().validate(loaded.deployment)
    assert "triton_tensor_parallel_unsupported" in _codes(issues)


def test_triton_health_path_must_be_ready(deployment) -> None:
    loaded = deployment("triton", mutate=lambda p: p["spec"]["health"].update({"path": "/health"}))
    issues = TritonAdapter().validate(loaded.deployment)
    assert "triton_health_path_invalid" in _codes(issues)


def test_triton_missing_model_directory(deployment, tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "identity").mkdir(parents=True)
    loaded = deployment(
        "triton",
        mutate=lambda p: p["spec"]["model"].update({"path": str(repo), "id": "absent"}),
    )
    issues = TritonAdapter().validate(loaded.deployment)
    assert "triton_model_missing" in _codes(issues)


def test_triton_trust_remote_code_rejected(deployment) -> None:
    loaded = deployment(
        "triton", mutate=lambda p: p["spec"]["model"].update({"trust_remote_code": True})
    )
    issues = TritonAdapter().validate(loaded.deployment)
    assert "trust_remote_code_unsupported" in _codes(issues)


def test_dynamo_rejects_unknown_engine_option(deployment) -> None:
    loaded = deployment(
        "dynamo", mutate=lambda p: p["spec"]["engine_options"].update({"bogus": True})
    )
    issues = DynamoAdapter().validate(loaded.deployment)
    assert "unknown_engine_option" in _codes(issues)


def test_dynamo_rejects_distributed_mode(deployment) -> None:
    loaded = deployment(
        "dynamo", mutate=lambda p: p["spec"]["engine_options"].update({"distributed": True})
    )
    issues = DynamoAdapter().validate(loaded.deployment)
    assert "dynamo_distributed_unsupported" in _codes(issues)


def test_dynamo_rejects_non_vllm_backend(deployment) -> None:
    loaded = deployment(
        "dynamo", mutate=lambda p: p["spec"]["engine_options"].update({"backend": "sglang"})
    )
    issues = DynamoAdapter().validate(loaded.deployment)
    assert "dynamo_backend_unsupported" in _codes(issues)


def test_dynamo_rejects_nixl_connector(deployment) -> None:
    loaded = deployment(
        "dynamo", mutate=lambda p: p["spec"]["engine_options"].update({"connector": "nixl"})
    )
    issues = DynamoAdapter().validate(loaded.deployment)
    assert "dynamo_connector_unsupported" in _codes(issues)


def test_dynamo_invalid_namespace(deployment) -> None:
    loaded = deployment(
        "dynamo", mutate=lambda p: p["spec"]["engine_options"].update({"namespace": "Bad Name"})
    )
    issues = DynamoAdapter().validate(loaded.deployment)
    assert "dynamo_namespace_invalid" in _codes(issues)


def test_dynamo_health_path_invalid(deployment) -> None:
    loaded = deployment("dynamo", mutate=lambda p: p["spec"]["health"].update({"path": "/ready"}))
    issues = DynamoAdapter().validate(loaded.deployment)
    assert "dynamo_health_path_invalid" in _codes(issues)


def test_s3_source_rejected_by_adapter(deployment) -> None:
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"]["model"].update({"source": "s3", "path": "s3://bucket/model"}),
    )
    issues = VllmAdapter().validate(loaded.deployment)
    assert "model_source_unsupported" in _codes(issues)
    assert any(issue.unsupported for issue in issues)


def test_vllm_requires_gpu(deployment) -> None:
    def mutate(payload):
        payload["spec"]["resources"].update({"gpu_count": 0})
        payload["spec"]["resources"].pop("gpu_device_ids", None)
        payload["spec"]["resources"].update(
            {"tensor_parallel_size": 1, "pipeline_parallel_size": 1}
        )

    loaded = deployment("vllm", mutate=mutate)
    issues = VllmAdapter().validate(loaded.deployment)
    assert "gpu_required" in _codes(issues)


def test_literal_secret_warning(deployment) -> None:
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"]["env"].update({"BAD": "hf_" + "a" * 30}),
    )
    issues = VllmAdapter().validate(loaded.deployment)
    warnings = [i for i in issues if i.code == "literal_secret_suspected"]
    assert warnings
    assert "a" * 30 not in warnings[0].message


def test_public_bind_warning(deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"]["serving"].update({"host": "0.0.0.0"}))
    issues = VllmAdapter().validate(loaded.deployment)
    assert "public_bind" in _codes(issues)


def test_metrics_port_unsupported_for_vllm(deployment) -> None:
    loaded = deployment(
        "vllm", mutate=lambda p: p["spec"]["serving"].update({"metrics_port": 18001})
    )
    issues = VllmAdapter().validate(loaded.deployment)
    assert "metrics_port_unsupported" in _codes(issues)


def test_grpc_port_unsupported_for_vllm(deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"]["serving"].update({"grpc_port": 18001}))
    issues = VllmAdapter().validate(loaded.deployment)
    assert "grpc_port_unsupported" in _codes(issues)


def test_reserved_model_volume_rejected(deployment, tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"].update(
            {"volumes": [{"host": str(data), "container": "/models/model"}]}
        ),
    )
    issues = VllmAdapter().validate(loaded.deployment)
    assert "reserved_volume_path" in _codes(issues)


def test_dtype_allowlist(deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"]["model"].update({"dtype": "bfloat16"}))
    assert "dtype_unsupported" not in _codes(VllmAdapter().validate(loaded.deployment))
    loaded = deployment(
        "vllm", name="bad-dtype", mutate=lambda p: p["spec"]["model"].update({"dtype": "int2"})
    )
    assert "dtype_unsupported" in _codes(VllmAdapter().validate(loaded.deployment))


def test_env_engine_options_are_not_silently_accepted(deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"].update({"engine_options": {"x": 1}}))
    issues = VllmAdapter().validate(loaded.deployment)
    assert "unknown_engine_option" in _codes(issues)


def test_validation_does_not_assert_model_fit() -> None:
    # The adapter only inspects declared values; no measured memory claim exists.
    issues = VllmAdapter().validate(
        load_deployment(PROJECT_ROOT / "templates/vllm/qwen2.5-7b.yaml").deployment
    )
    assert all("fits" not in issue.message.lower() for issue in issues)


def test_triton_rejects_dtype(deployment) -> None:
    loaded = deployment("triton", mutate=lambda p: p["spec"]["model"].update({"dtype": "bfloat16"}))
    issues = TritonAdapter().validate(loaded.deployment)
    assert "dtype_unsupported" in _codes(issues)
