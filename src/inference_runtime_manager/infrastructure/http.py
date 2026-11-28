"""httpx-backed HTTP client with no retries and no environment proxies."""

from __future__ import annotations

from collections.abc import Mapping

import httpx

from inference_runtime_manager.ports.http import HttpRequestError, HttpResponse

MAX_BODY_CHARS = 64 * 1024


class HttpxHttpClient:
    def get(
        self,
        url: str,
        *,
        timeout: float,
        headers: Mapping[str, str] | None = None,
    ) -> HttpResponse:
        try:
            with httpx.Client(
                timeout=httpx.Timeout(timeout),
                follow_redirects=False,
                trust_env=False,
            ) as client:
                response = client.get(url, headers=dict(headers or {}))
        except httpx.TimeoutException as exc:
            raise HttpRequestError(
                f"request timed out after {timeout:g}s: {url}",
                kind="timeout",
            ) from exc
        except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
            raise HttpRequestError(
                f"connection failed: {url}: {exc}",
                kind="connection_error",
            ) from exc
        except httpx.RequestError as exc:
            raise HttpRequestError(
                f"request failed: {url}: {exc}",
                kind="request_error",
            ) from exc
        return HttpResponse(
            status_code=response.status_code,
            text=response.text[:MAX_BODY_CHARS],
            headers={key.lower(): value for key, value in response.headers.items()},
            elapsed_ms=int(response.elapsed.total_seconds() * 1000),
        )
