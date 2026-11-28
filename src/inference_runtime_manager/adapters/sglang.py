"""SGLang launch_server adapter.

Verified against upstream SGLang v0.3.6 ``ServerArgs``:

* Image ``lmsysorg/sglang:v0.3.6-cu124`` has no conflicting entrypoint, so the
  full command must start with ``python3 -m sglang.launch_server``.
* CLI flags: ``--model-path``, ``--host``, ``--port``, ``--tp-size``,
  ``--context-length``, ``--mem-fraction-static``, ``--max-running-requests``,
  ``--served-model-name``, ``--quantization``, ``--trust-remote-code``,
  ``--dtype``, ``--enable-metrics``.
* There is no pipeline-parallel flag in v0.3.6 and no ``--revision`` flag.
  A non-null Hugging Face revision therefore produces a validation warning
  instead of being silently ignored.
* Health endpoint: ``GET /health`` returns 200.
* Model listing: ``GET /v1/models``.
* Metrics: ``GET /metrics`` when ``--enable-metrics`` is passed.
"""

from __future__ import annotations

from inference_runtime_manager.adapters.base import (
    require_option,
    warning,
)
from inference_runtime_manager.adapters.simple import SingleContainerAdapter
from inference_runtime_manager.domain.config import InferenceDeployment
from inference_runtime_manager.domain.validation import ValidationIssue

SGLANG_QUANTIZATION_METHODS = frozenset(
    {"awq", "awq_marlin", "bitsandbytes", "fp8", "gptq", "gptq_marlin", "marlin"}
)


class SglangAdapter(SingleContainerAdapter):
    name = "sglang"
    display_name = "SGLang"
    default_image = "lmsysorg/sglang:latest"
    api_protocol = "openai"
    docs_url = "https://docs.sglang.ai/backend/server_arguments.html"
    supported_quantizations = SGLANG_QUANTIZATION_METHODS
    dtype_choices = frozenset({"auto", "half", "float16", "bfloat16", "float", "float32"})
    supports_pipeline_parallel = False
    requires_gpu = True

    def validate_engine(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        issues = super().validate_engine(deployment)
        issues.extend(require_option(deployment.spec.engine_options, set(), self.name))
        model = deployment.spec.model
        if model.source == "huggingface" and model.revision is not None:
            issues.append(
                warning(
                    "revision_not_supported",
                    "SGLang v0.3.6 launch_server has no --revision flag; the model "
                    f"revision {model.revision!r} will not be enforced. Use a local "
                    "path resolved by model-artifact-manager for reproducible revisions.",
                    field="spec.model.revision",
                )
            )
        return issues

    def container_command(self, deployment: InferenceDeployment) -> list[str]:
        model = deployment.spec.model
        resources = deployment.spec.resources
        command: list[str] = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            self.model_reference(deployment),
            "--host",
            "0.0.0.0",
            "--port",
            str(self.internal_port(deployment)),
            "--served-model-name",
            self.served_model_name(deployment),
            "--tp-size",
            str(resources.tensor_parallel_size),
            "--mem-fraction-static",
            str(resources.gpu_memory_utilization),
            "--enable-metrics",
        ]
        if resources.max_model_len is not None:
            command.extend(["--context-length", str(resources.max_model_len)])
        if resources.max_num_seqs is not None:
            command.extend(["--max-running-requests", str(resources.max_num_seqs)])
        if model.quantization:
            command.extend(["--quantization", model.quantization])
        if model.dtype:
            command.extend(["--dtype", model.dtype])
        if model.trust_remote_code:
            command.append("--trust-remote-code")
        command.extend(deployment.spec.runtime.extra_args)
        return command
