from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from inference_runtime_manager.cli import app
from tests.conftest import PROJECT_ROOT


@pytest.fixture
def cli(monkeypatch, fake_services):
    app_module = importlib.import_module("inference_runtime_manager.cli.app")
    monkeypatch.setattr(app_module, "build_services", lambda state_dir: fake_services)
    return CliRunner()


def _template(engine: str = "vllm") -> str:
    return str(next((PROJECT_ROOT / "templates" / engine).glob("*.yaml")))


def test_version(cli) -> None:
    result = cli.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "inference-runtime 0.1.0" in result.output
    assert "python" in result.output


def test_root_version_flag(cli) -> None:
    result = cli.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "inference-runtime 0.1.0" in result.output


def test_engines_json(cli) -> None:
    result = cli.invoke(app, ["engines", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert {entry["name"] for entry in payload["engines"]} == {
        "vllm",
        "sglang",
        "triton",
        "dynamo",
    }


def test_templates_and_filter(cli) -> None:
    result = cli.invoke(app, ["templates", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert len(payload["templates"]) >= 4
    filtered = cli.invoke(app, ["templates", "vllm", "--json"])
    assert filtered.exit_code == 0
    assert all(t["engine"] == "vllm" for t in json.loads(filtered.stdout)["templates"])


def test_templates_unknown_engine(cli) -> None:
    result = cli.invoke(app, ["templates", "ollama"])
    assert result.exit_code == 4


def test_list_empty(cli) -> None:
    result = cli.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "no deployments" in result.output


def test_validate_triton_has_no_warnings(cli) -> None:
    result = cli.invoke(app, ["validate", "-f", _template("triton")])
    assert result.exit_code == 0
    assert "valid" in result.output


def test_validate_gpu_warning_exit_2(cli, fake_services) -> None:
    fake_services.gpu.available = False
    result = cli.invoke(app, ["validate", "-f", _template("vllm"), "--json"])
    assert result.exit_code == 2
    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert payload["warnings"]
    assert payload["warnings"][0]["code"] == "gpu_unavailable"


def test_validate_require_gpu_exit_4(cli, fake_services) -> None:
    fake_services.gpu.available = False
    result = cli.invoke(app, ["validate", "-f", _template("vllm"), "--require-gpu"])
    assert result.exit_code == 4
    assert "error" in result.output.lower()


def test_validate_unknown_engine_exit_4(cli, tmp_path: Path) -> None:
    path = tmp_path / "unknown.yaml"
    path.write_text(
        """apiVersion: pai/v1
kind: InferenceDeployment
metadata:
  name: unknown
spec:
  engine: ollama
  model:
    id: llama3
    source: huggingface
  resources:
    gpu_count: 1
  serving:
    port: 18000
""",
        encoding="utf-8",
    )
    result = cli.invoke(app, ["validate", "-f", str(path)])
    assert result.exit_code == 4


def test_validate_invalid_yaml_exit_3(cli, tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("apiVersion: [", encoding="utf-8")
    result = cli.invoke(app, ["validate", "-f", str(path)])
    assert result.exit_code == 3


def test_validate_check_image_missing_exit_3(cli, fake_services) -> None:
    fake_services.docker.missing_images.add("vllm/vllm-openai:v0.6.3")
    result = cli.invoke(app, ["validate", "-f", _template("vllm"), "--check-image", "--json"])
    assert result.exit_code == 3
    payload = json.loads(result.stdout)
    assert any(error["code"] == "image_not_found" for error in payload["errors"])


def test_render_dry_run_no_docker_or_state(cli, fake_services) -> None:
    result = cli.invoke(app, ["render", "-f", _template("vllm"), "--dry-run"])
    assert result.exit_code == 0
    document = yaml.safe_load(result.stdout)
    assert document["name"] == "pai-qwen-chat"
    assert fake_services.docker.calls == []
    assert not (fake_services.state.root / "deployments").exists()


def test_render_to_output_directory(cli, tmp_path: Path) -> None:
    output = tmp_path / "render"
    result = cli.invoke(app, ["render", "-f", _template("vllm"), "--output", str(output)])
    assert result.exit_code == 0
    assert (output / "compose.yaml").is_file()
    assert (output / "deployment.yaml").is_file()
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["endpoint_url"] == "http://127.0.0.1:8000"
    assert str(output / "compose.yaml") in result.stdout


def test_render_dry_run_and_output_conflict(cli, tmp_path: Path) -> None:
    result = cli.invoke(
        app,
        [
            "render",
            "-f",
            _template("vllm"),
            "--dry-run",
            "--output",
            str(tmp_path / "x"),
        ],
    )
    assert result.exit_code == 3


def test_render_missing_file(cli) -> None:
    result = cli.invoke(app, ["render", "-f", "/nope.yaml", "--dry-run"])
    assert result.exit_code == 3


def test_deploy_dry_run_no_docker_or_state(cli, fake_services) -> None:
    result = cli.invoke(app, ["deploy", "-f", _template("vllm"), "--dry-run"])
    assert result.exit_code == 0
    assert "up -d" in result.stdout
    assert "name: pai-qwen-chat" in result.stdout
    assert fake_services.docker.calls == []
    assert fake_services.state.read_registry().deployments == {}


def test_update_requires_yes_dry_run_and_success(cli, fake_services) -> None:
    assert cli.invoke(app, ["deploy", "-f", _template("vllm")]).exit_code == 0
    fake_services.docker.calls.clear()

    refused = cli.invoke(app, ["update", "qwen-chat", "--image", "vllm/vllm-openai:v0.6.4"])
    assert refused.exit_code == 3
    assert "--yes" in refused.output
    assert fake_services.docker.calls == []

    preview = cli.invoke(
        app,
        ["update", "qwen-chat", "--image", "vllm/vllm-openai:v0.6.4", "--dry-run"],
    )
    assert preview.exit_code == 0
    assert "dry run" in preview.output
    assert "docker pull vllm/vllm-openai:v0.6.4" in preview.output
    assert fake_services.docker.calls == []

    updated = cli.invoke(
        app,
        ["update", "qwen-chat", "--image", "vllm/vllm-openai:v0.6.4", "--yes"],
    )
    assert updated.exit_code == 0, updated.output
    assert "updated qwen-chat" in updated.output
    assert fake_services.state.get_deployment("qwen-chat").image == "vllm/vllm-openai:v0.6.4"


def test_update_unknown_deployment_exit_3(cli) -> None:
    result = cli.invoke(app, ["update", "missing", "--dry-run"])
    assert result.exit_code == 3


def test_install_dry_run(cli, fake_services) -> None:
    result = cli.invoke(app, ["install", "vllm", "--dry-run"])
    assert result.exit_code == 0
    assert "docker pull vllm/vllm-openai:latest" in result.output
    assert "no state was written" in result.output
    assert fake_services.docker.calls == []


def test_install_requires_yes(cli, fake_services) -> None:
    result = cli.invoke(app, ["install", "vllm"])
    assert result.exit_code == 3
    assert "--yes" in result.output
    assert fake_services.docker.calls == []


def test_full_cli_lifecycle(cli, fake_services) -> None:
    deploy_result = cli.invoke(app, ["deploy", "-f", _template("vllm")])
    assert deploy_result.exit_code == 0, deploy_result.output
    assert "deployed qwen-chat" in deploy_result.output

    status_result = cli.invoke(app, ["status", "qwen-chat", "--json"])
    assert status_result.exit_code == 0
    status = json.loads(status_result.stdout)
    assert status["deployments"][0]["health"]["state"] == "ok"
    assert status["deployments"][0]["api_protocol"] == "openai"

    list_result = cli.invoke(app, ["list", "--json"])
    assert list_result.exit_code == 0
    assert json.loads(list_result.stdout)["deployments"][0]["name"] == "qwen-chat"

    logs_result = cli.invoke(app, ["logs", "qwen-chat", "--tail", "1"])
    assert logs_result.exit_code == 0
    assert "fake engine ready" not in logs_result.output
    assert "listening on 0.0.0.0:8000" in logs_result.output

    health_result = cli.invoke(app, ["health", "qwen-chat", "--json"])
    assert health_result.exit_code == 0
    assert json.loads(health_result.stdout)["health"]["state"] == "ok"

    no_yes = cli.invoke(app, ["stop", "qwen-chat"])
    assert no_yes.exit_code == 3
    stopped = cli.invoke(app, ["stop", "qwen-chat", "--yes"])
    assert stopped.exit_code == 0
    assert "stopped qwen-chat" in stopped.output
    stopped_status = cli.invoke(app, ["status", "qwen-chat"])
    assert stopped_status.exit_code == 0
    assert "containers: stopped" in stopped_status.output

    restarted = cli.invoke(app, ["restart", "qwen-chat", "--yes"])
    assert restarted.exit_code == 0
    removed = cli.invoke(app, ["remove", "qwen-chat", "--yes"])
    assert removed.exit_code == 0
    remaining = json.loads(cli.invoke(app, ["list", "--json"]).stdout)
    assert remaining["deployments"] == []


def test_health_warning_exit_2(cli, fake_services) -> None:
    assert cli.invoke(app, ["deploy", "-f", _template("vllm")]).exit_code == 0
    fake_services.http.model_ids = ["other-model"]
    result = cli.invoke(app, ["health", "qwen-chat", "--json"])
    assert result.exit_code == 2
    payload = json.loads(result.stdout)
    assert payload["health"]["model"]["state"] == "not_ready"


def test_health_error_exit_1(cli, fake_services) -> None:
    assert cli.invoke(app, ["deploy", "-f", _template("vllm")]).exit_code == 0
    fake_services.http.status_overrides["/health"] = 503
    result = cli.invoke(app, ["health", "qwen-chat", "--json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["health"]["state"] == "error"


def test_logs_redacts_token(cli, fake_services) -> None:
    assert cli.invoke(app, ["deploy", "-f", _template("vllm")]).exit_code == 0
    fake_services.docker.log_lines = ["runtime | token=secretvalue"]
    result = cli.invoke(app, ["logs", "qwen-chat"])
    assert result.exit_code == 0
    assert "secretvalue" not in result.output
    assert "***" in result.output


def test_remove_keep_state_cli(cli, fake_services) -> None:
    deployed = cli.invoke(app, ["deploy", "-f", _template("vllm")])
    assert deployed.exit_code == 0
    record = fake_services.state.get_deployment("qwen-chat")
    result = cli.invoke(app, ["remove", "qwen-chat", "--yes", "--keep-state"])
    assert result.exit_code == 0
    assert "preserved" in result.output
    assert fake_services.state.resolve(record.state_dir).is_dir()


def test_status_unknown_exit_3(cli) -> None:
    result = cli.invoke(app, ["status", "missing"])
    assert result.exit_code == 3


def test_health_unknown_exit_3(cli) -> None:
    result = cli.invoke(app, ["health", "missing"])
    assert result.exit_code == 3


def test_stop_dry_run_cli_has_no_docker_calls(cli, fake_services) -> None:
    assert cli.invoke(app, ["deploy", "-f", _template("vllm")]).exit_code == 0
    fake_services.docker.calls.clear()
    result = cli.invoke(app, ["stop", "qwen-chat", "--dry-run"])
    assert result.exit_code == 0
    assert "would run" in result.output
    assert fake_services.docker.calls == []


def test_usage_errors_exit_3(cli) -> None:
    assert cli.invoke(app, ["no-such-command"]).exit_code == 3
    assert cli.invoke(app, ["deploy", "--bogus"]).exit_code == 3


def test_demo_command(cli) -> None:
    result = cli.invoke(app, ["demo"])
    assert result.exit_code == 0
    assert "demo completed" in result.output
    assert "No Docker daemon" in result.output


def test_install_success_cli_and_engines_status(cli, fake_services) -> None:
    result = cli.invoke(app, ["install", "vllm", "--yes", "--image", "vllm/vllm-openai:v0.6.3"])
    assert result.exit_code == 0
    assert "installed vllm" in result.output
    assert fake_services.docker.calls == ["pull:vllm/vllm-openai:v0.6.3"]
    engines = json.loads(cli.invoke(app, ["engines", "--json"]).stdout)
    vllm = next(engine for engine in engines["engines"] if engine["name"] == "vllm")
    assert vllm["installed_image"] == "vllm/vllm-openai:v0.6.3"


def test_install_pull_denied_exit_1(cli, fake_services) -> None:
    fake_services.docker.pull_failures.add("vllm/vllm-openai:latest")
    result = cli.invoke(app, ["install", "vllm", "--yes"])
    assert result.exit_code == 1
    assert "denied" in result.output


def test_deploy_no_config_exit_3(cli, monkeypatch) -> None:
    monkeypatch.delenv("PAI_CONFIG_FILE", raising=False)
    result = cli.invoke(app, ["deploy", "--dry-run"])
    assert result.exit_code == 3
    assert "configuration file" in result.output


def test_validate_uses_pai_config_file(cli, monkeypatch) -> None:
    monkeypatch.setenv("PAI_CONFIG_FILE", _template("triton"))
    result = cli.invoke(app, ["validate", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["valid"] is True


def test_status_empty_json(cli, fake_services) -> None:
    result = cli.invoke(app, ["status", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.stdout)["deployments"] == []
    assert fake_services.docker.calls == []


def test_restart_and_remove_dry_run(cli, fake_services) -> None:
    assert cli.invoke(app, ["deploy", "-f", _template("vllm")]).exit_code == 0
    fake_services.docker.calls.clear()
    restart = cli.invoke(app, ["restart", "qwen-chat", "--dry-run"])
    assert restart.exit_code == 0
    assert "would run" in restart.output
    remove = cli.invoke(app, ["remove", "qwen-chat", "--dry-run"])
    assert remove.exit_code == 0
    assert "down --remove-orphans" in remove.output
    assert fake_services.docker.calls == []


def test_health_stopped_exit_1(cli, fake_services) -> None:
    assert cli.invoke(app, ["deploy", "-f", _template("vllm")]).exit_code == 0
    assert cli.invoke(app, ["stop", "qwen-chat", "--yes"]).exit_code == 0
    result = cli.invoke(app, ["health", "qwen-chat", "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["health"]["state"] == "error"


def test_deploy_compose_failure_exit_1(cli, fake_services) -> None:
    fake_services.docker.fail_up = True
    result = cli.invoke(app, ["deploy", "-f", _template("vllm")])
    assert result.exit_code == 1
    assert "rollback" in result.output


def test_sigterm_handler_raises_keyboard_interrupt() -> None:
    from inference_runtime_manager.cli.app import _termination_handler

    with pytest.raises(KeyboardInterrupt):
        _termination_handler(15, None)
