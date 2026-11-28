"""Host port reservation and conflict checks."""

from __future__ import annotations

from inference_runtime_manager.adapters.base import RuntimeAdapter
from inference_runtime_manager.application.context import Services
from inference_runtime_manager.domain.config import InferenceDeployment
from inference_runtime_manager.domain.errors import PortConflictError
from inference_runtime_manager.domain.paths import host_overlap
from inference_runtime_manager.domain.state import DeploymentRecord, PortReservation


def reservations_for(
    adapter: RuntimeAdapter, deployment: InferenceDeployment
) -> list[PortReservation]:
    return [
        PortReservation(host=host, port=port) for host, port in adapter.published_ports(deployment)
    ]


def check_ports(
    services: Services,
    reservations: list[PortReservation],
    existing: dict[str, DeploymentRecord],
    *,
    current_name: str,
    check_socket: bool = True,
) -> None:
    for name, record in existing.items():
        if name == current_name:
            continue
        for requested in reservations:
            for reserved in record.published_ports:
                if requested.port == reserved.port and host_overlap(requested.host, reserved.host):
                    raise PortConflictError(
                        f"port {requested.port} on {requested.host} is reserved by "
                        f"deployment {name!r} ({reserved.host}:{reserved.port})"
                    )
    seen: set[tuple[str, int]] = set()
    for reservation in reservations:
        key = (reservation.host, reservation.port)
        if key in seen:
            raise PortConflictError(
                f"duplicate port reservation {reservation.host}:{reservation.port}"
            )
        seen.add(key)
        if check_socket and not services.ports.is_available(reservation.host, reservation.port):
            raise PortConflictError(
                f"host port {reservation.host}:{reservation.port} is already in use"
            )
