"""Host, port and URL helpers."""

from __future__ import annotations


def format_host(host: str) -> str:
    """Return a host suitable for inclusion in a URL (IPv6 needs brackets)."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def endpoint_url(host: str, port: int) -> str:
    return f"http://{format_host(host)}:{port}"


def connect_host(host: str) -> str:
    """A host that this machine can connect to for a server bound to ``host``."""
    if host in {"0.0.0.0", "::"}:
        return "127.0.0.1"
    if host == "::1":
        return "::1"
    return host


def host_overlap(left: str, right: str) -> bool:
    """Whether two bind addresses can compete for the same port."""
    wildcard = {"0.0.0.0", "::"}
    return left == right or left in wildcard or right in wildcard


def join_url(base: str, path: str) -> str:
    if not path.startswith("/"):
        path = "/" + path
    return base.rstrip("/") + path
