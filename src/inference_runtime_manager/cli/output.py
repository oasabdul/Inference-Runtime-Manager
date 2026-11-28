"""CLI output helpers (plain text, no Rich tables)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence

import typer

from inference_runtime_manager.domain.validation import ValidationIssue


def json_output(payload: object) -> None:
    typer.echo(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False))


def issue_line(issue: ValidationIssue) -> str:
    label = {"error": "ERROR", "warning": "WARNING", "info": "INFO"}[issue.severity.value]
    location = f" [{issue.field}]" if issue.field else ""
    hint = f"\n  hint: {issue.hint}" if issue.hint else ""
    return f"{label} [{issue.code}]{location}: {issue.message}{hint}"


def echo_issues(issues: Iterable[ValidationIssue], *, err: bool = True) -> None:
    for issue in issues:
        typer.echo(issue_line(issue), err=err)


def table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            if index < len(widths):
                widths[index] = max(widths[index], len(str(cell)))
    typer.echo("  ".join(header.ljust(widths[index]) for index, header in enumerate(headers)))
    typer.echo("  ".join("-" * width for width in widths))
    for row in rows:
        typer.echo("  ".join(str(cell).ljust(widths[index]) for index, cell in enumerate(row)))


def shorten(value: str, length: int) -> str:
    return value if len(value) <= length else value[: max(0, length - 1)] + "…"
