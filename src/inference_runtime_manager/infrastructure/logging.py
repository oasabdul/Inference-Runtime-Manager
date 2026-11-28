"""Structured CLI logging following the collection conventions."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import UTC, datetime
from typing import Any

from inference_runtime_manager import __version__

SERVICE_VERSION = __version__


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str) -> None:
        super().__init__()
        self.service = service

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat()
            .replace("+00:00", "Z"),
            "level": record.levelname.lower(),
            "service": self.service,
            "version": SERVICE_VERSION,
            "message": record.getMessage(),
        }
        context = getattr(record, "context", None)
        if isinstance(context, dict):
            payload.update({str(key): value for key, value in context.items()})
        if record.exc_info:
            payload["error_type"] = record.exc_info[0].__name__ if record.exc_info[0] else None
        return json.dumps(payload, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    def __init__(self, service: str) -> None:
        super().__init__(fmt=f"%(asctime)s %(levelname)s {service}: %(message)s")

    def format(self, record: logging.LogRecord) -> str:
        rendered = super().format(record)
        context = getattr(record, "context", None)
        if isinstance(context, dict) and context:
            suffix = " ".join(f"{key}={value}" for key, value in context.items())
            rendered = f"{rendered} {suffix}"
        return rendered


_CONFIGURED: tuple[str, str, str] | None = None


def configure_logging(
    *,
    level: str | None = None,
    fmt: str | None = None,
    service: str | None = None,
    environ: dict[str, str] | None = None,
    force: bool = False,
) -> logging.Logger:
    global _CONFIGURED
    environ = dict(os.environ) if environ is None else environ
    chosen_level = (level or environ.get("PAI_LOG_LEVEL", "warning")).lower()
    chosen_format = (fmt or environ.get("PAI_LOG_FORMAT", "json")).lower()
    chosen_service = service or environ.get("PAI_SERVICE_NAME", "inference-runtime")
    if chosen_level not in {"debug", "info", "warning", "error", "critical"}:
        chosen_level = "warning"
    if chosen_format not in {"json", "text"}:
        chosen_format = "json"

    key = (chosen_level, chosen_format, chosen_service)
    logger = logging.getLogger("inference_runtime_manager")
    if key == _CONFIGURED and not force:
        return logger

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        JsonFormatter(chosen_service) if chosen_format == "json" else TextFormatter(chosen_service)
    )
    logger.addHandler(handler)
    logger.setLevel(chosen_level.upper())
    logger.propagate = False
    _CONFIGURED = key
    return logger
