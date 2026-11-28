"""Runtime adapters (built-in and plugin registry)."""

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.adapters.registry import AdapterRegistry, builtin_adapters

__all__ = ["AdapterRegistry", "RuntimeAdapter", "builtin_adapters"]
