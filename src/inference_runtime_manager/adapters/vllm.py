"""vLLM OpenAI-compatible server adapter.

Verified against upstream vLLM v0.6.3:

* Docker image entrypoint: ``python3 -m vllm.entrypoints.openai.api_server``
* CLI flags: ``--model``, ``--revision``, ``--tensor-parallel-size``,
  ``--pipeline-parallel-size``, ``--max-model-len``,
  ``--gpu-memory-utilization``, ``--max-num-seqs``, ``--quantization``,
  ``--served-model-name``, ``--host``, ``--port``, ``--trust-remote-code``,
  ``--dtype``, ``--load-format``
* Health endpoint: ``GET /health`` returns 200 when the engine is healthy
* Model listing: ``GET /v1/models``
* Metrics: ``GET /metrics`` on the same port

The image entrypoint accepts server flags as its command, so the Compose
command is a flag-only vector.
"""

from __future__ import annotations

from inference_runtime_manager.adapters.base import require_option
from inference_runtime_manager.adapters.simple import SingleContainerAdapter
from inference_runtime_manager.domain.config import InferenceDeployment
from inference_runtime_manager.domain.validation import ValidationIssue

# vllm/model_executor/layers/quantization/__init__.py at v0.6.3
VLLM_QUANTIZATION_METHODS = frozenset(
    {
        "aqlm",
        "awq",
        "awq_marlin",
        "bitsandbytes",
        "compressed-tensors",
        "deepspeedfp",
        "experts_int8",
        "fbgemm_fp8",
        "fp8",
        "gguf",
        "gptq",
        "gptq_marlin",
        "gptq_marlin_24",
        "ipex",
        "marlin",
        "modelopt",
        "neuron_quant",
        "qqq",
        "tpu_int8",
    }
)


class VllmAdapter(SingleContainerAdapter):
    name = "vllm"
    display_name = "vLLM"
    default_image = "vllm/vllm-openai:latest"
    api_protocol = "openai"
    docs_url = "https://docs.vllm.ai/en/v0.6.3/serving/openai_compatible_server.html"
    supported_quantizations = VLLM_QUANTIZATION_METHODS
    dtype_choices = frozenset({"auto", "half", "float16", "bfloat16", "float", "float32"})
    supports_pipeline_parallel = True
    requires_gpu = True

    def validate_engine(self, deployment: InferenceDeployment) -> list[ValidationIssue]:
        issues = super().validate_engine(deployment)
        issues.extend(require_option(deployment.spec.engine_options, set(), self.name))
        return issues

    def container_command(self, deployment: InferenceDeployment) -> list[str]:
        model = deployment.spec.model
        resources = deployment.spec.resources
        served_name = self.served_model_name(deployment)

        command: list[str] = [
            "--model",
            self.model_reference(deployment),
        ]
        if model.revision and model.source == "huggingface":
            command.extend(["--revision", model.revision])
        command.extend(
            [
                "--served-model-name",
                served_name,
                "--host",
                "0.0.0.0",
                "--port",
                str(self.internal_port(deployment)),
                "--tensor-parallel-size",
                str(resources.tensor_parallel_size),
                "--pipeline-parallel-size",
                str(resources.pipeline_parallel_size),
                "--gpu-memory-utilization",
                str(resources.gpu_memory_utilization),
            ]
        )
        if resources.max_model_len is not None:
            command.extend(["--max-model-len", str(resources.max_model_len)])
        if resources.max_num_seqs is not None:
            command.extend(["--max-num-seqs", str(resources.max_num_seqs)])
        if model.quantization:
            command.extend(["--quantization", model.quantization])
            if model.quantization == "bitsandbytes":
                command.extend(["--load-format", "bitsandbytes"])
        if model.dtype:
            command.extend(["--dtype", model.dtype])
        if model.trust_remote_code:
            command.append("--trust-remote-code")
        command.extend(deployment.spec.runtime.extra_args)
        return command
