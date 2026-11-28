"""Minimal Triton Python-backend model used by the repository example.

It returns its input tensor unchanged. No weights, model download, GPU, or
network access is required. This is a plumbing example, not an LLM.
"""

import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    def initialize(self, args):
        self.model_name = args["model_name"]

    def execute(self, requests):
        responses = []
        for request in requests:
            input_tensor = pb_utils.get_input_tensor_by_name(request, "INPUT0")
            output = pb_utils.Tensor("OUTPUT0", input_tensor.as_numpy())
            responses.append(
                pb_utils.InferenceResponse(
                    output_tensors=[output],
                )
            )
        return responses
