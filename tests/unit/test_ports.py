from __future__ import annotations

import pytest

from inference_runtime_manager.adapters.registry import AdapterRegistry
from inference_runtime_manager.application.ports import check_ports, reservations_for
from inference_runtime_manager.domain.config import load_deployment
from inference_runtime_manager.domain.errors import PortConflictError
from inference_runtime_manager.domain.state import PortReservation
from tests.conftest import PROJECT_ROOT


def _reservations(engine: str = "vllm"):
    loaded = load_deployment(next((PROJECT_ROOT / "templates" / engine).glob("*.yaml")))
    adapter = AdapterRegistry.with_builtins(load_plugins=False).get(engine)
    return reservations_for(adapter, loaded.deployment)


def test_reservations_for_vllm() -> None:
    reservations = _reservations("vllm")
    assert [(item.host, item.port) for item in reservations] == [("127.0.0.1", 8000)]


def test_reservations_for_triton_include_all_ports() -> None:
    reservations = _reservations("triton")
    assert [(item.host, item.port) for item in reservations] == [
        ("127.0.0.1", 8000),
        ("127.0.0.1", 8001),
        ("127.0.0.1", 8002),
    ]


def test_recorded_port_conflict(fake_services, record_factory) -> None:
    record = record_factory("other")
    with pytest.raises(PortConflictError, match="reserved by deployment"):
        check_ports(
            fake_services,
            [PortReservation(host="127.0.0.1", port=18000)],
            {"other": record},
            current_name="new",
        )


def test_wildcard_conflict(fake_services, record_factory) -> None:
    record = record_factory("other")
    with pytest.raises(PortConflictError):
        check_ports(
            fake_services,
            [PortReservation(host="0.0.0.0", port=18000)],
            {"other": record},
            current_name="new",
        )


def test_duplicate_reservations(fake_services) -> None:
    with pytest.raises(PortConflictError, match="duplicate"):
        check_ports(
            fake_services,
            [
                PortReservation(host="127.0.0.1", port=18000),
                PortReservation(host="127.0.0.1", port=18000),
            ],
            {},
            current_name="new",
        )


def test_socket_check_can_be_skipped(fake_services) -> None:
    fake_services.ports.unavailable.add(18000)
    check_ports(
        fake_services,
        [PortReservation(host="127.0.0.1", port=18000)],
        {},
        current_name="new",
        check_socket=False,
    )
    assert fake_services.ports.calls == []


def test_socket_check_failure(fake_services) -> None:
    fake_services.ports.unavailable.add(18000)
    with pytest.raises(PortConflictError, match="already in use"):
        check_ports(
            fake_services,
            [PortReservation(host="127.0.0.1", port=18000)],
            {},
            current_name="new",
        )
