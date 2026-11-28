"""HTTP client port used for health and model-readiness probes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class HttpResponse:
    status_code: int
    text: str
    headers: Mapping[str, str]
    elapsed_ms: int


class HttpRequestError(Exception):
    """Connection failure, DNS failure or timeout."""

    def __init__(self, message: str, *, kind: str = "request_error") -> None:
        super().__init__(message)
        self.kind = kind


class HttpClient(Protocol):
    def get(
        self,
        url: str,
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        """Perform one GET request; no automatic retries."""
