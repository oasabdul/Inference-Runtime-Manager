"""Built-in adapters and the plugin-aware adapter registry."""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Iterable
from typing import Any

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.adapters.dynamo import DynamoAdapter
from inference_runtime_manager.adapters.sglang import SglangAdapter
from inference_runtime_manager.adapters.triton import TritonAdapter
from inference_runtime_manager.adapters.vllm import VllmAdapter
from inference_runtime_manager.domain.errors import (
    AdapterRegistryError,
    UnsupportedEngineError,
)

ENTRY_POINT_GROUP = "pai.runtime_adapters"


def builtin_adapters() -> tuple[RuntimeAdapter, ...]:
    return (VllmAdapter(), SglangAdapter(), TritonAdapter(), DynamoAdapter())


class AdapterRegistry:
    def __init__(self, adapters: Iterable[RuntimeAdapter] = ()) -> None:
        self._adapters: dict[str, RuntimeAdapter] = {}
        self._by_engine: dict[str, RuntimeAdapter] = {}
        self.plugin_errors: list[str] = []
        for adapter in adapters:
            self.register(adapter)

    @classmethod
    def with_builtins(
        cls,
        *,
        load_plugins: bool = True,
        entry_points: Callable[[], Iterable[Any]] | None = None,
    ) -> AdapterRegistry:
        registry = cls(builtin_adapters())
        if load_plugins:
            registry.load_entry_points(entry_points)
        return registry

    def register(self, adapter: RuntimeAdapter) -> None:
        if not isinstance(adapter, RuntimeAdapter):
            raise AdapterRegistryError(
                f"adapter {adapter!r} does not implement the RuntimeAdapter interface"
            )
        name = getattr(adapter, "name", "")
        if not name or not isinstance(name, str):
            raise AdapterRegistryError("adapter.name must be a non-empty string")
        if name in self._adapters:
            raise AdapterRegistryError(f"adapter already registered: {name}")
        engines = tuple(adapter.supported_engines)
        if not engines or any(not engine for engine in engines):
            raise AdapterRegistryError(f"adapter {name} declares no supported engines")
        for engine in engines:
            existing = self._by_engine.get(engine)
            if existing is not None:
                raise AdapterRegistryError(
                    f"engine {engine!r} is already provided by adapter {existing.name}"
                )
        self._adapters[name] = adapter
        for engine in engines:
            self._by_engine[engine] = adapter

    def load_entry_points(self, provider: Callable[[], Iterable[Any]] | None = None) -> None:
        if provider is None:
            discovered = importlib.metadata.entry_points()
            if hasattr(discovered, "select"):
                entries = list(discovered.select(group=ENTRY_POINT_GROUP))
            else:  # pragma: no cover - Python 3.10 compatibility guard
                entries = list(discovered.get(ENTRY_POINT_GROUP, []))
        else:
            entries = list(provider())
        for entry in entries:
            label = getattr(entry, "name", repr(entry))
            try:
                loaded = entry.load()
                adapter = loaded() if isinstance(loaded, type) else loaded
                if not isinstance(adapter, RuntimeAdapter):
                    adapter = loaded() if callable(loaded) else adapter
                if not isinstance(adapter, RuntimeAdapter):
                    raise AdapterRegistryError(
                        f"entry point {label!r} did not return a RuntimeAdapter"
                    )
                self.register(adapter)
            except Exception as exc:  # noqa: BLE001 - a plugin must not break the CLI
                self.plugin_errors.append(f"{label}: {exc}")

    def get(self, engine: str) -> RuntimeAdapter:
        adapter = self._by_engine.get(engine.strip().lower())
        if adapter is None:
            available = ", ".join(sorted(self._by_engine)) or "none"
            raise UnsupportedEngineError(
                f"unsupported engine {engine!r}; available engines: {available}"
            )
        return adapter

    def all(self) -> list[RuntimeAdapter]:
        return [self._adapters[name] for name in sorted(self._adapters)]

    def engine_names(self) -> list[str]:
        return sorted(self._by_engine)

    def engines_for(self, adapter: RuntimeAdapter) -> tuple[str, ...]:
        return tuple(
            engine for engine, registered in self._by_engine.items() if registered is adapter
        )

    def __contains__(self, engine: object) -> bool:
        return isinstance(engine, str) and engine in self._by_engine
