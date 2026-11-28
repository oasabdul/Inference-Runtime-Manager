from __future__ import annotations

import copy
from datetime import UTC, datetime
from pathlib import Path

import pytest
import yaml

from inference_runtime_manager.adapters.registry import AdapterRegistry
from inference_runtime_manager.application.context import Services
from inference_runtime_manager.domain.config import LoadedDeployment, load_deployment
from inference_runtime_manager.domain.state import (
    DeploymentRecord,
    ModelProbeRecord,
    Phase,
    PortReservation,
    ProbeKind,
    ProbeRecord,
)
from inference_runtime_manager.infrastructure.fake import (
    FakeClock,
    FakeDockerRunner,
    FakeGpuProbe,
    FakeHttpClient,
    FakePortChecker,
)
from inference_runtime_manager.infrastructure.state_store import FileStateStore
from inference_runtime_manager.infrastructure.templates import FileTemplateCatalog

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def base_deployment(engine: str = "vllm") -> dict:
    payload = {
        "apiVersion": "pai/v1",
        "kind": "InferenceDeployment",
        "metadata": {"name": "test-deploy"},
        "spec": {
            "engine": engine,
            "runtime": {"image": "example/engine:v1.2.3", "version": "1.2.3"},
            "model": {"id": "example/model", "source": "huggingface", "revision": "main"},
            "resources": {
                "gpu_count": 1,
                "gpu_device_ids": ["0"],
                "tensor_parallel_size": 1,
                "pipeline_parallel_size": 1,
                "gpu_memory_utilization": 0.9,
                "max_model_len": 4096,
                "max_num_seqs": 32,
            },
            "serving": {
                "host": "127.0.0.1",
                "port": 18000,
                "served_model_name": "test-chat",
            },
            "env": {"HF_TOKEN": "${HF_TOKEN:-}"},
            "health": {
                "path": "/health",
                "timeout_seconds": 2,
                "interval_seconds": 1,
                "startup_timeout_seconds": 5,
            },
        },
    }
    if engine == "triton":
        payload["spec"]["model"] = {
            "id": "identity",
            "source": "local",
            "path": str(PROJECT_ROOT / "examples" / "triton-model-repository"),
        }
        payload["spec"]["resources"]["gpu_count"] = 0
        payload["spec"]["resources"].pop("gpu_device_ids")
        payload["spec"]["serving"].update(
            {
                "port": 18000,
                "grpc_port": 18001,
                "metrics_port": 18002,
                "served_model_name": "identity",
            }
        )
        payload["spec"]["health"]["path"] = "/v2/health/ready"
        payload["spec"]["health"]["startup_timeout_seconds"] = 5
    if engine == "dynamo":
        payload["spec"]["engine_options"] = {
            "backend": "vllm",
            "connector": "none",
            "namespace": "test",
        }
    return payload


@pytest.fixture
def project_root() -> Path:
    return PROJECT_ROOT


@pytest.fixture
def fake_services(tmp_path: Path) -> Services:
    return Services(
        registry=AdapterRegistry.with_builtins(load_plugins=False),
        state=FileStateStore(tmp_path / "state"),
        docker=FakeDockerRunner(),
        http=FakeHttpClient(),
        clock=FakeClock(),
        ports=FakePortChecker(),
        gpu=FakeGpuProbe(count=4),
        templates=FileTemplateCatalog(PROJECT_ROOT / "templates"),
    )


@pytest.fixture
def write_deployment(tmp_path: Path):
    counter = 0

    def _write(payload: dict, filename: str | None = None) -> LoadedDeployment:
        nonlocal counter
        counter += 1
        path = tmp_path / (filename or f"deployment-{counter}.yaml")
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return load_deployment(path)

    return _write


@pytest.fixture
def deployment(write_deployment, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "")

    def _deployment(
        engine: str = "vllm",
        *,
        name: str = "test-deploy",
        mutate=None,
        filename: str | None = None,
    ) -> LoadedDeployment:
        payload = copy.deepcopy(base_deployment(engine))
        payload["metadata"]["name"] = name
        if mutate is not None:
            mutate(payload)
        return write_deployment(payload, filename=filename)

    return _deployment


@pytest.fixture
def record_factory():
    def _record(name: str = "test-deploy", **overrides) -> DeploymentRecord:
        now = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
        defaults = {
            "name": name,
            "engine": "vllm",
            "adapter": "vllm",
            "project_name": f"pai-{name}",
            "state_dir": f"deployments/{name}",
            "compose_file": f"deployments/{name}/compose.yaml",
            "source_config": f"/tmp/{name}.yaml",
            "image": "vllm/vllm-openai:v0.6.3",
            "images": ["vllm/vllm-openai:v0.6.3"],
            "endpoint_url": "http://127.0.0.1:18000",
            "health_url": "http://127.0.0.1:18000/health",
            "metrics_url": "http://127.0.0.1:18000/metrics",
            "model_id": "Qwen/Qwen2.5-7B-Instruct@main",
            "served_model_name": "test-chat",
            "model_cache_path": None,
            "host": "127.0.0.1",
            "port": 18000,
            "gpu_count": 1,
            "services": ["runtime"],
            "published_ports": [PortReservation(host="127.0.0.1", port=18000)],
            "probe": ProbeRecord(
                health_path="/health",
                health_expected_status=200,
                timeout_seconds=2,
                interval_seconds=1,
                startup_timeout_seconds=5,
                model_probe=ModelProbeRecord(
                    kind=ProbeKind.openai_models,
                    path="/v1/models",
                    expected="test-chat",
                ),
            ),
            "phase": Phase.running,
            "created_at": now,
            "updated_at": now,
        }
        defaults.update(overrides)
        return DeploymentRecord(**defaults)

    return _record
