from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from inference_runtime_manager.domain.config import load_deployment
from inference_runtime_manager.domain.errors import ConfigurationError
from tests.conftest import base_deployment


def test_loads_valid_configuration(deployment) -> None:
    loaded = deployment("vllm")
    assert loaded.deployment.metadata.name == "test-deploy"
    assert loaded.deployment.spec.engine == "vllm"
    assert loaded.deployment.spec.model.id == "example/model"
    assert loaded.raw_text


def test_env_interpolation_in_configuration_fields(write_deployment, monkeypatch) -> None:
    monkeypatch.setenv("TEST_REGISTRY", "registry.internal")
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["runtime"]["image"] = "${TEST_REGISTRY}/vllm:v1.2.3"
    loaded = write_deployment(payload)
    assert loaded.deployment.spec.runtime.image == "registry.internal/vllm:v1.2.3"


def test_env_default_is_used(write_deployment, monkeypatch) -> None:
    monkeypatch.delenv("MISSING_REGISTRY", raising=False)
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["runtime"]["image"] = "${MISSING_REGISTRY:-docker.io}/vllm:v1"
    loaded = write_deployment(payload)
    assert loaded.deployment.spec.runtime.image == "docker.io/vllm:v1"


def test_missing_env_var_fails(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["runtime"]["image"] = "${DEFINITELY_NOT_SET}/vllm:v1"
    with pytest.raises(ConfigurationError, match="DEFINITELY_NOT_SET"):
        write_deployment(payload)


def test_spec_env_references_remain_literal(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["env"]["HF_TOKEN"] = "${HF_TOKEN:-}"
    loaded = write_deployment(payload)
    assert loaded.deployment.spec.env["HF_TOKEN"] == "${HF_TOKEN:-}"


def test_unknown_top_level_key_is_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["unknown"] = True
    with pytest.raises(ConfigurationError, match="unknown"):
        write_deployment(payload)


def test_unknown_metadata_key_is_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["metadata"]["labels"] = {"x": "y"}
    with pytest.raises(ConfigurationError, match="labels"):
        write_deployment(payload)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("apiVersion", "pai/v2", "apiVersion"),
        ("kind", "Deployment", "kind"),
    ],
)
def test_api_contract_is_enforced(write_deployment, field, value, message) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload[field] = value
    with pytest.raises(ConfigurationError, match=message):
        write_deployment(payload)


def test_invalid_name_is_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["metadata"]["name"] = "Bad Name"
    with pytest.raises(ConfigurationError, match="name must match"):
        write_deployment(payload)


@pytest.mark.parametrize("port", [0, 65536, -1])
def test_invalid_port_is_rejected(write_deployment, port) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["serving"]["port"] = port
    with pytest.raises(ConfigurationError, match="port"):
        write_deployment(payload)


@pytest.mark.parametrize("utilization", [0, 1.1, -0.1])
def test_invalid_gpu_utilization_is_rejected(write_deployment, utilization) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["resources"]["gpu_memory_utilization"] = utilization
    with pytest.raises(ConfigurationError, match="gpu_memory_utilization"):
        write_deployment(payload)


def test_parallelism_exceeding_gpu_count_is_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["resources"].update(
        {"tensor_parallel_size": 2, "pipeline_parallel_size": 2, "gpu_count": 2}
    )
    payload["spec"]["resources"].pop("gpu_device_ids")
    with pytest.raises(ConfigurationError, match="exceeds gpu_count"):
        write_deployment(payload)


def test_parallelism_without_gpus_is_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("triton"))
    payload["spec"]["resources"]["tensor_parallel_size"] = 2
    with pytest.raises(ConfigurationError, match="requires gpu_count"):
        write_deployment(payload)


def test_gpu_device_ids_must_match_count(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["resources"]["gpu_device_ids"] = ["0", "1"]
    with pytest.raises(ConfigurationError, match="gpu_device_ids"):
        write_deployment(payload)


def test_duplicate_gpu_device_ids_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["resources"]["gpu_device_ids"] = ["0", "0"]
    with pytest.raises(ConfigurationError, match="duplicates"):
        write_deployment(payload)


def test_local_model_requires_existing_directory(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["model"] = {"id": "local/model", "source": "local", "path": "/does/not/exist"}
    with pytest.raises(ConfigurationError, match="does not exist"):
        write_deployment(payload)


def test_local_model_path_resolved_relative_to_config(tmp_path: Path, write_deployment) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["model"] = {"id": "local/model", "source": "local", "path": "model"}
    loaded = write_deployment(payload)
    assert loaded.deployment.spec.model.path == str(model_dir.resolve())


def test_huggingface_source_rejects_path(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["model"]["path"] = "/some/path"
    with pytest.raises(ConfigurationError, match="model.path"):
        write_deployment(payload)


def test_missing_local_path_is_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["model"] = {"id": "local/model", "source": "local"}
    with pytest.raises(ConfigurationError, match="model.path"):
        write_deployment(payload)


def test_s3_source_requires_path_at_load_time(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["model"] = {"id": "s3/model", "source": "s3"}
    with pytest.raises(ConfigurationError, match="model.path"):
        write_deployment(payload)


def test_volume_host_must_exist(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["volumes"] = [{"host": "/nope", "container": "/data"}]
    with pytest.raises(ConfigurationError, match="does not exist"):
        write_deployment(payload)


def test_volume_relative_path_resolved(tmp_path: Path, write_deployment) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["volumes"] = [{"host": "data", "container": "/data"}]
    loaded = write_deployment(payload)
    assert loaded.deployment.spec.volumes[0].host == str(data_dir.resolve())


@pytest.mark.parametrize("container", ["relative", "/with:colon", ""])
def test_invalid_volume_container_path(write_deployment, container) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["volumes"] = [{"host": str(Path.cwd()), "container": container}]
    with pytest.raises(ConfigurationError, match="container"):
        write_deployment(payload)


def test_duplicate_volume_paths_rejected(tmp_path: Path, write_deployment) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["volumes"] = [
        {"host": "data", "container": "/data"},
        {"host": "data", "container": "/data"},
    ]
    with pytest.raises(ConfigurationError, match="duplicate volume"):
        write_deployment(payload)


def test_invalid_env_key_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["env"]["BAD-KEY"] = "value"
    with pytest.raises(ConfigurationError, match="environment variable"):
        write_deployment(payload)


def test_env_value_must_be_string(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["env"]["COUNT"] = 1
    with pytest.raises(ConfigurationError, match="spec.env.COUNT"):
        write_deployment(payload)


def test_invalid_health_path_rejected(write_deployment) -> None:
    payload = copy.deepcopy(base_deployment("vllm"))
    payload["spec"]["health"]["path"] = "health"
    with pytest.raises(ConfigurationError, match="health.path"):
        write_deployment(payload)


def test_invalid_yaml_is_a_configuration_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("apiVersion: [", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="invalid YAML"):
        load_deployment(path)


def test_missing_file_is_a_configuration_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="not found"):
        load_deployment(tmp_path / "missing.yaml")


def test_with_name_validates_and_uses_new_name(deployment) -> None:
    loaded = deployment("vllm")
    renamed = loaded.deployment.with_name("new-name")
    assert renamed.metadata.name == "new-name"
    with pytest.raises(ConfigurationError):
        renamed.with_name("Bad Name")


def test_with_runtime_image_reports_validation_detail(deployment) -> None:
    loaded = deployment("vllm")
    updated = loaded.deployment.with_runtime_image("example/engine:v2")
    assert updated.spec.runtime.image == "example/engine:v2"
    with pytest.raises(ConfigurationError, match="without whitespace") as excinfo:
        loaded.deployment.with_runtime_image("bad image")
    assert "image override" in str(excinfo.value)


def test_yaml_example_from_brief_is_accepted(write_deployment) -> None:
    payload = yaml.safe_load(
        """
apiVersion: pai/v1
kind: InferenceDeployment
metadata:
  name: qwen-chat
spec:
  engine: vllm
  runtime:
    image: vllm/vllm-openai:v0.6.3
    version: "0.6.3"
  model:
    id: Qwen/Qwen2.5-7B-Instruct
    source: huggingface
    revision: main
    path: null
    quantization: null
  resources:
    gpu_count: 1
    tensor_parallel_size: 1
    pipeline_parallel_size: 1
    gpu_memory_utilization: 0.9
    max_model_len: 8192
    max_num_seqs: 64
  serving:
    host: 127.0.0.1
    port: 8000
    served_model_name: qwen-chat
  env: {}
  health:
    path: /health
    timeout_seconds: 5
    interval_seconds: 10
    startup_timeout_seconds: 300
"""
    )
    loaded = write_deployment(payload)
    assert loaded.deployment.spec.serving.port == 8000
