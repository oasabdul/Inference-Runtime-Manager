"""Best-effort secret redaction for logs and captured command output."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

REDACTED = "***"

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "hf_***"),
    (re.compile(r"\b(?:sk|rk|pk)-[A-Za-z0-9_-]{16,}\b"), REDACTED),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"), REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), REDACTED),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1***"),
    (
        re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic)\s+)\S+"),
        r"\1***",
    ),
    (
        re.compile(
            r"(?i)(\b[A-Za-z0-9]*[_-]?"
            r"(?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password)"
            r"\b\s*[:=]\s*)(['\"]?)([^\s'\",}]+)(\2)"
        ),
        r"\1\2***\4",
    ),
    (
        re.compile(
            r"(?i)(--(?:api-key|access-token|auth-token|token|secret|password)(?:=|\s+))\S+"
        ),
        r"\1***",
    ),
    (
        re.compile(r"([A-Za-z][A-Za-z0-9+.-]*://[^/\s:@]+:)[^@\s/]+@"),
        r"\1***@",
    ),
)


def redact(text: str) -> str:
    if not text:
        return text
    for pattern, replacement in _PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def redact_lines(lines: Iterable[str]) -> Iterator[str]:
    for line in lines:
        yield redact(line)
