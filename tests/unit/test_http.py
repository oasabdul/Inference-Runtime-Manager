from __future__ import annotations

from dataclasses import replace

import httpx
import pytest
import respx

from inference_runtime_manager.application.health import HealthChecker
from inference_runtime_manager.infrastructure.http import HttpxHttpClient
from inference_runtime_manager.ports.http import HttpRequestError


@pytest.mark.usefixtures("record_factory")
class TestHealthChecker:
    def _services(self, fake_services):
        return replace(fake_services, http=HttpxHttpClient())

    @respx.mock
    def test_ok_and_ready(self, fake_services, record_factory) -> None:
        record = record_factory()
        respx.get("http://127.0.0.1:18000/health").mock(return_value=httpx.Response(200, text=""))
        respx.get("http://127.0.0.1:18000/v1/models").mock(
            return_value=httpx.Response(200, json={"object": "list", "data": [{"id": "test-chat"}]})
        )
        health = HealthChecker(self._services(fake_services)).check(record)
        assert health.state == "ok"
        assert health.model.state == "ready"
        assert {check.name for check in health.checks} == {"health", "model"}

    @respx.mock
    def test_http_500_is_error(self, fake_services, record_factory) -> None:
        record = record_factory()
        respx.get("http://127.0.0.1:18000/health").mock(
            return_value=httpx.Response(500, text="boom")
        )
        respx.get("http://127.0.0.1:18000/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "test-chat"}]})
        )
        health = HealthChecker(self._services(fake_services)).check(record)
        assert health.state == "error"
        health_check = next(c for c in health.checks if c.name == "health")
        assert health_check.state == "error"

    @respx.mock
    def test_http_timeout_is_error(self, fake_services, record_factory) -> None:
        record = record_factory()
        respx.get("http://127.0.0.1:18000/health").mock(
            side_effect=httpx.ConnectTimeout("timed out")
        )
        respx.get("http://127.0.0.1:18000/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "test-chat"}]})
        )
        health = HealthChecker(self._services(fake_services)).check(record)
        assert health.state == "error"
        assert "timed out" in health.checks[0].detail

    @respx.mock
    def test_connection_refused_is_error(self, fake_services, record_factory) -> None:
        record = record_factory()
        respx.get("http://127.0.0.1:18000/health").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        respx.get("http://127.0.0.1:18000/v1/models").mock(
            side_effect=httpx.ConnectError("connection refused")
        )
        health = HealthChecker(self._services(fake_services)).check(record)
        assert health.state == "error"
        assert any("connection" in check.detail for check in health.checks)

    @respx.mock
    def test_malformed_model_json_is_warning(self, fake_services, record_factory) -> None:
        record = record_factory()
        respx.get("http://127.0.0.1:18000/health").mock(return_value=httpx.Response(200, text=""))
        respx.get("http://127.0.0.1:18000/v1/models").mock(
            return_value=httpx.Response(200, text="not-json")
        )
        health = HealthChecker(self._services(fake_services)).check(record)
        assert health.state == "warning"
        assert health.model.state == "not_ready"

    @respx.mock
    def test_model_missing_is_warning(self, fake_services, record_factory) -> None:
        record = record_factory()
        respx.get("http://127.0.0.1:18000/health").mock(return_value=httpx.Response(200, text=""))
        respx.get("http://127.0.0.1:18000/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "other"}]})
        )
        health = HealthChecker(self._services(fake_services)).check(record)
        assert health.state == "warning"
        assert health.model.state == "not_ready"
        assert "not listed" in health.model.detail

    @respx.mock
    def test_auth_header_is_sent_when_env_var_present(
        self, fake_services, record_factory, monkeypatch
    ) -> None:
        monkeypatch.setenv("TEST_API_KEY", "secret-token-value")
        record = record_factory(
            probe=record_factory().probe.model_copy(update={"api_key_env": "TEST_API_KEY"})
        )
        health_route = respx.get("http://127.0.0.1:18000/health").mock(
            return_value=httpx.Response(200, text="")
        )
        model_route = respx.get("http://127.0.0.1:18000/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "test-chat"}]})
        )
        HealthChecker(self._services(fake_services)).check(record)
        expected_header = "Bearer secret-token-value"
        assert health_route.calls.last.request.headers["authorization"] == expected_header
        assert model_route.calls.last.request.headers["authorization"] == expected_header

    @respx.mock
    def test_missing_api_key_env_is_warning(
        self, fake_services, record_factory, monkeypatch
    ) -> None:
        monkeypatch.delenv("MISSING_API_KEY", raising=False)
        record = record_factory(
            probe=record_factory().probe.model_copy(update={"api_key_env": "MISSING_API_KEY"})
        )
        respx.get("http://127.0.0.1:18000/health").mock(return_value=httpx.Response(200, text=""))
        health = HealthChecker(self._services(fake_services)).check(record)
        assert health.state == "warning"
        assert health.model.state == "unknown"
        assert "not set" in health.model.detail

    def test_stopped_container_produces_error_without_http(
        self, fake_services, record_factory
    ) -> None:
        record = record_factory()
        health = HealthChecker(fake_services).check(record, [])
        assert health.state == "error"
        assert health.checks[0].name == "containers"


def test_http_client_raises_timeout(monkeypatch) -> None:
    client = HttpxHttpClient()
    with respx.mock:
        respx.get("http://example.invalid/health").mock(
            side_effect=httpx.ReadTimeout("read timeout")
        )
        with pytest.raises(HttpRequestError) as caught:
            client.get("http://example.invalid/health", timeout=0.01)
    assert caught.value.kind == "timeout"


def test_http_client_truncates_body() -> None:
    client = HttpxHttpClient()
    with respx.mock:
        respx.get("http://example.invalid/").mock(
            return_value=httpx.Response(200, text="x" * (70 * 1024))
        )
        response = client.get("http://example.invalid/", timeout=1)
    assert len(response.text) == 64 * 1024
