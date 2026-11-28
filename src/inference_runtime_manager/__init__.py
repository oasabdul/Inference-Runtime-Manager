"""inference-runtime-manager: lifecycle orchestration for inference engines."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("inference-runtime-manager")
except PackageNotFoundError:  # pragma: no cover - running from an unpacked source tree
    __version__ = "0.1.0"

__all__ = ["__version__"]
