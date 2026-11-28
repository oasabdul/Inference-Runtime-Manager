from __future__ import annotations

from pathlib import Path

import yaml

from inference_runtime_manager.adapters.dynamo import DynamoAdapter
from inference_runtime_manager.adapters.sglang import SglangAdapter
from inference_runtime_manager.adapters.triton import TritonAdapter
from inference_runtime_manager.adapters.vllm import VllmAdapter
from inference_runtime_manager.domain.config import load_deployment
from inference_runtime_manager.infrastructure.compose import render_compose_yaml
from tests.conftest import PROJECT_ROOT


def _load(relative: str):
    return load_deployment(PROJECT_ROOT / relative)


def test_vllm_compose_contract() -> None:
    loaded = _load("templates/vllm/qwen2.5-7b.yaml")
    plan = VllmAdapter().render_compose(loaded.deployment, Path("/tmp/state"))
    service = plan.compose["services"]["runtime"]
    assert plan.project_name == "pai-qwen-chat"
    assert plan.primary_service == "runtime"
    assert service["image"] == "vllm/vllm-openai:v0.6.3"
    assert service["ports"] == ["127.0.0.1:8000:8000"]
    assert service["environment"]["HF_TOKEN"] == "${HF_TOKEN:-}"
    assert service["environment"]["NVIDIA_VISIBLE_DEVICES"] == "0"
    assert service["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] == ["0"]
    assert service["command"][0:2] == ["--model", "Qwen/Qwen2.5-7B-Instruct"]
    assert "--revision" in service["command"]
    assert "--tensor-parallel-size" in service["command"]
    assert "--served-model-name" in service["command"]
    assert "HF_TOKEN" not in yaml.safe_dump(service["command"])
    assert "hf-cache" in service["volumes"][0]
    assert plan.compose["volumes"]["hf-cache"] == {}
    assert plan.endpoint_url == "http://127.0.0.1:8000"
    assert plan.health_url == "http://127.0.0.1:8000/health"
    assert plan.metrics_url == "http://127.0.0.1:8000/metrics"


def test_vllm_quantization_adds_load_format() -> None:
    loaded = _load("templates/vllm/qwen2.5-7b.yaml")
    deployment = loaded.deployment.model_copy(
        update={
            "spec": loaded.deployment.spec.model_copy(
                update={
                    "model": loaded.deployment.spec.model.model_copy(
                        update={"quantization": "bitsandbytes"}
                    )
                }
            )
        }
    )
    plan = VllmAdapter().render_compose(deployment, Path("/tmp/state"))
    command = plan.compose["services"]["runtime"]["command"]
    assert command[command.index("--quantization") + 1] == "bitsandbytes"
    assert "--load-format" in command


def test_sglang_compose_contract() -> None:
    loaded = _load("templates/sglang/llama-3.1-8b.yaml")
    plan = SglangAdapter().render_compose(loaded.deployment, Path("/tmp/state"))
    service = plan.compose["services"]["runtime"]
    assert service["image"] == "lmsysorg/sglang:v0.3.6-cu124"
    assert service["ports"] == ["127.0.0.1:30000:30000"]
    assert service["command"][:3] == ["python3", "-m", "sglang.launch_server"]
    command = service["command"]
    assert command[command.index("--model-path") + 1] == "meta-llama/Llama-3.1-8B-Instruct"
    assert command[command.index("--tp-size") + 1] == "1"
    assert command[command.index("--mem-fraction-static") + 1] == "0.88"
    assert "--enable-metrics" in command
    assert "--revision" not in command
    assert plan.metrics_url == "http://127.0.0.1:30000/metrics"


def test_triton_compose_contract() -> None:
    loaded = _load("templates/triton/ensemble-example.yaml")
    plan = TritonAdapter().render_compose(loaded.deployment, Path("/tmp/state"))
    service = plan.compose["services"]["runtime"]
    assert service["image"] == "nvcr.io/nvidia/tritonserver:24.10-py3"
    assert service["ports"] == [
        "127.0.0.1:8000:8000",
        "127.0.0.1:8001:8001",
        "127.0.0.1:8002:8002",
    ]
    assert service["command"][0] == "tritonserver"
    assert "--model-repository=/models" in service["command"]
    assert "--http-port=8000" in service["command"]
    assert "--grpc-port=8001" in service["command"]
    assert "--metrics-port=8002" in service["command"]
    assert service["volumes"][0].endswith("triton-model-repository:/models:ro")
    assert "deploy" not in service
    assert plan.health_url == "http://127.0.0.1:8000/v2/health/ready"
    assert plan.metrics_url == "http://127.0.0.1:8002/metrics"
    assert plan.notes


def test_dynamo_compose_contract() -> None:
    loaded = _load("templates/dynamo/qwen2.5-7b.yaml")
    plan = DynamoAdapter().render_compose(loaded.deployment, Path("/tmp/state"))
    services = plan.compose["services"]
    assert list(services) == ["etcd", "nats", "frontend", "worker"]
    assert services["etcd"]["image"] == "bitnamilegacy/etcd:3.6.1"
    assert services["nats"]["image"] == "nats:2.11.4"
    assert services["nats"]["command"] == ["-js"]
    assert services["frontend"]["ports"] == ["127.0.0.1:8000:8000"]
    assert services["frontend"]["command"][:3] == [
        "python3",
        "-m",
        "dynamo.frontend",
    ]
    assert services["worker"]["image"].endswith("vllm-runtime:0.6.1")
    worker_command = services["worker"]["command"]
    assert worker_command[0:3] == ["python3", "-m", "dynamo.vllm"]
    assert "--connector" in worker_command
    assert worker_command[worker_command.index("--connector") + 1] == "none"
    assert "--enforce-eager" in worker_command
    assert services["frontend"]["environment"]["NATS_SERVER"] == "nats://nats:4222"
    assert services["frontend"]["environment"]["ETCD_ENDPOINTS"] == "http://etcd:2379"
    assert services["worker"]["environment"]["DYN_SYSTEM_PORT"] == "9090"
    assert "ports" not in services["worker"]
    assert "deploy" in services["worker"]
    assert "deploy" not in services["frontend"]
    assert plan.primary_service == "frontend"
    assert plan.images == (
        "nvcr.io/nvidia/ai-dynamo/vllm-runtime:0.6.1",
        "bitnamilegacy/etcd:3.6.1",
        "nats:2.11.4",
    )
    assert "&id" not in render_compose_yaml(plan)


def test_compose_rendering_is_deterministic() -> None:
    loaded = _load("templates/vllm/qwen2.5-7b.yaml")
    adapter = VllmAdapter()
    first = render_compose_yaml(adapter.render_compose(loaded.deployment, Path("/tmp/a")))
    second = render_compose_yaml(adapter.render_compose(loaded.deployment, Path("/tmp/b")))
    assert first == second
    parsed = yaml.safe_load(first)
    assert parsed["name"] == "pai-qwen-chat"
    assert parsed["services"]["runtime"]["labels"]["pai.runtime.managed"] == "true"


def test_local_model_is_mounted_and_not_hf_cache(deployment, tmp_path: Path) -> None:
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"]["model"].update(
            {"source": "local", "path": str(model_dir), "revision": None}
        ),
    )
    plan = VllmAdapter().render_compose(loaded.deployment, tmp_path)
    service = plan.compose["services"]["runtime"]
    assert service["command"][service["command"].index("--model") + 1] == "/models/model"
    assert f"{model_dir.resolve()}:/models/model:ro" in service["volumes"]
    assert "volumes" not in plan.compose
    assert "--revision" not in service["command"]


def test_extra_volume_mounts(deployment, tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    loaded = deployment(
        "vllm",
        mutate=lambda p: p["spec"].update(
            {"volumes": [{"host": str(data), "container": "/data", "read_only": False}]}
        ),
    )
    plan = VllmAdapter().render_compose(loaded.deployment, tmp_path)
    assert f"{data.resolve()}:/data:rw" in plan.compose["services"]["runtime"]["volumes"]


def test_wildcard_host_maps_to_loopback_endpoint(deployment) -> None:
    loaded = deployment("vllm", mutate=lambda p: p["spec"]["serving"].update({"host": "0.0.0.0"}))
    plan = VllmAdapter().render_compose(loaded.deployment, Path("/tmp/state"))
    assert plan.compose["services"]["runtime"]["ports"] == ["0.0.0.0:18000:18000"]
    assert plan.endpoint_url == "http://127.0.0.1:18000"


def test_healthcheck_command_uses_configured_path(deployment) -> None:
    loaded = deployment(
        "vllm", mutate=lambda p: p["spec"]["health"].update({"path": "/custom-health"})
    )
    plan = VllmAdapter().render_compose(loaded.deployment, Path("/tmp/state"))
    healthcheck = plan.compose["services"]["runtime"]["healthcheck"]
    assert healthcheck["test"][:3] == ["CMD", "python3", "-c"]
    assert "http://127.0.0.1:18000/custom-health" in healthcheck["test"][3]


def test_probe_metadata_for_each_adapter() -> None:
    expected = {
        "vllm": ("/health", "openai_models", "/v1/models", "qwen-chat"),
        "sglang": ("/health", "openai_models", "/v1/models", "llama-3.1-8b"),
        "triton": ("/v2/health/ready", "triton_ready", "/v2/models/{model}/ready", "identity"),
        "dynamo": ("/health", "openai_models", "/v1/models", "qwen-chat"),
    }
    for engine, values in expected.items():
        path = next((PROJECT_ROOT / "templates" / engine).glob("*.yaml"))
        loaded = load_deployment(path)
        adapter = {
            "vllm": VllmAdapter,
            "sglang": SglangAdapter,
            "triton": TritonAdapter,
            "dynamo": DynamoAdapter,
        }[engine]()
        probe = adapter.probe(loaded.deployment)
        assert probe.health_path == values[0]
        assert probe.model_probe.kind.value == values[1]
        assert probe.model_probe.path == values[2]
        assert probe.model_probe.expected == values[3]


def test_plan_contains_all_required_compose_keys() -> None:
    for engine in ("vllm", "sglang", "triton", "dynamo"):
        path = next((PROJECT_ROOT / "templates" / engine).glob("*.yaml"))
        loaded = load_deployment(path)
        adapter = {
            "vllm": VllmAdapter,
            "sglang": SglangAdapter,
            "triton": TritonAdapter,
            "dynamo": DynamoAdapter,
        }[engine]()
        plan = adapter.render_compose(loaded.deployment, Path("/tmp/state"))
        assert plan.compose["name"] == plan.project_name
        for _name, service in plan.compose["services"].items():
            assert "image" in service
            assert "restart" in service
            assert service["labels"]["pai.runtime.deployment"] == loaded.deployment.metadata.name
            assert service["labels"]["pai.runtime.engine"] == engine
