"""Typer CLI implementation.

Exit codes (documented in README):

* 0 success
* 1 failed operation (including health errors and safety refusals)
* 2 validation warning / degraded health
* 3 usage or configuration error
* 4 unsupported environment or runtime
"""

import contextlib
import functools
import os
import signal
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import typer
from typer.core import TyperCommand, TyperGroup

from inference_runtime_manager import __version__
from inference_runtime_manager.adapters.registry import AdapterRegistry
from inference_runtime_manager.application.catalog import (
    list_deployments,
    list_engines,
    list_templates,
)
from inference_runtime_manager.application.context import Services
from inference_runtime_manager.application.demo import run_demo
from inference_runtime_manager.application.deploy import deploy
from inference_runtime_manager.application.install import install_engine
from inference_runtime_manager.application.lifecycle import (
    remove_deployment,
    restart_deployment,
    stop_deployment,
)
from inference_runtime_manager.application.logs import deployment_logs
from inference_runtime_manager.application.render import (
    render_deployment,
    write_render_artifacts,
)
from inference_runtime_manager.application.status import status_deployments
from inference_runtime_manager.application.update import update_deployment
from inference_runtime_manager.application.validation import (
    ValidationOptions,
    validate_deployment,
)
from inference_runtime_manager.cli.output import (
    echo_issues,
    issue_line,
    json_output,
    shorten,
    table,
)
from inference_runtime_manager.domain.config import load_deployment
from inference_runtime_manager.domain.errors import (
    AdapterRegistryError,
    ConfigurationError,
    ConfirmationRequiredError,
    DeploymentConflictError,
    DeploymentNotFoundError,
    DockerUnavailableError,
    OperationError,
    RuntimeManagerError,
    UnsupportedEngineError,
    UnsupportedEnvironmentError,
    ValidationFailedError,
)
from inference_runtime_manager.infrastructure.clock import SystemClock
from inference_runtime_manager.infrastructure.compose import render_compose_yaml
from inference_runtime_manager.infrastructure.docker import SubprocessDockerRunner
from inference_runtime_manager.infrastructure.http import HttpxHttpClient
from inference_runtime_manager.infrastructure.logging import configure_logging
from inference_runtime_manager.infrastructure.paths import resolve_state_root
from inference_runtime_manager.infrastructure.resources import (
    NvidiaSmiGpuProbe,
    SocketPortChecker,
)
from inference_runtime_manager.infrastructure.state_store import FileStateStore
from inference_runtime_manager.infrastructure.templates import FileTemplateCatalog


class PaiGroup(TyperGroup):
    """Map Typer/Click usage errors to the documented exit code 3."""

    def parse_args(self, ctx, args):
        try:
            return super().parse_args(ctx, args)
        except typer.TyperException as exc:
            exc.exit_code = 3
            raise

    def resolve_command(self, ctx, args):
        try:
            return super().resolve_command(ctx, args)
        except typer.TyperException as exc:
            exc.exit_code = 3
            raise

    def main(self, *args, **kwargs):
        try:
            return super().main(*args, **kwargs)
        except typer.TyperException as exc:
            typer.echo(f"error: {exc.format_message()}", err=True)
            raise SystemExit(3) from None


class PaiCommand(TyperCommand):
    """Map option/argument usage errors on subcommands to exit code 3."""

    def parse_args(self, ctx, args):
        try:
            return super().parse_args(ctx, args)
        except typer.TyperException as exc:
            exc.exit_code = 3
            raise


def command(name: str) -> Callable[[Callable[..., None]], Callable[..., None]]:
    return app.command(name, cls=PaiCommand)


app = typer.Typer(
    name="inference-runtime",
    help="Deploy and manage vLLM, SGLang, Triton and Dynamo through Docker Compose.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
    cls=PaiGroup,
)


@dataclass
class RuntimeContext:
    state_dir: Path
    _services: Services | None = None

    @property
    def services(self) -> Services:
        if self._services is None:
            self._services = build_services(self.state_dir)
        return self._services


def build_services(state_dir: Path) -> Services:
    return Services(
        registry=AdapterRegistry.with_builtins(),
        state=FileStateStore(state_dir),
        docker=SubprocessDockerRunner(),
        http=HttpxHttpClient(),
        clock=SystemClock(),
        ports=SocketPortChecker(),
        gpu=NvidiaSmiGpuProbe(),
        templates=FileTemplateCatalog(),
    )


def _exit_code(exc: RuntimeManagerError) -> int:
    if isinstance(
        exc,
        (
            UnsupportedEngineError,
            UnsupportedEnvironmentError,
            AdapterRegistryError,
            DockerUnavailableError,
        ),
    ):
        return 4
    if isinstance(
        exc,
        (
            ConfigurationError,
            ConfirmationRequiredError,
            DeploymentConflictError,
            DeploymentNotFoundError,
            ValidationFailedError,
        ),
    ):
        return 3
    return 1


def guarded(function: Callable[..., None]) -> Callable[..., None]:
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except SystemExit:
            raise
        except KeyboardInterrupt:
            typer.echo("interrupted", err=True)
            raise SystemExit(130) from None
        except RuntimeManagerError as exc:
            typer.echo(f"error: {exc}", err=True)
            raise SystemExit(_exit_code(exc)) from None

    return wrapper


def _context(ctx: typer.Context) -> RuntimeContext:
    assert isinstance(ctx.obj, RuntimeContext)
    return ctx.obj


def _config_path(value: str | None) -> str:
    if value:
        return value
    env_value = os.environ.get("PAI_CONFIG_FILE", "").strip()
    if env_value:
        return env_value
    raise ConfigurationError("no configuration file supplied; use -f/--file or set PAI_CONFIG_FILE")


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"inference-runtime {__version__}")
        raise SystemExit(0)


@app.callback()
def root(
    ctx: typer.Context,
    state_dir: Annotated[
        Path | None,
        typer.Option(
            "--state-dir",
            help="Override the state root (default: $XDG_STATE_HOME/pai/runtimes).",
            metavar="DIR",
        ),
    ] = None,
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show the version and exit.",
            metavar="",
        ),
    ] = False,
) -> None:
    del version
    configure_logging()
    ctx.obj = RuntimeContext(state_dir=resolve_state_root(state_dir))


@command("version")
@guarded
def version_command() -> None:
    """Print the CLI, Python and built-in adapter versions."""
    registry = AdapterRegistry.with_builtins()
    typer.echo(f"inference-runtime {__version__}")
    typer.echo(f"python {sys.version.split()[0]}")
    typer.echo(f"adapters {', '.join(registry.engine_names())}")


@command("engines")
@guarded
def engines_command(
    ctx: typer.Context,
    json_mode: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.", metavar="")
    ] = False,
) -> None:
    """List registered runtime adapters and installed images."""
    services = _context(ctx).services
    infos = list_engines(services)
    if json_mode:
        json_output(
            {
                "schema_version": 1,
                "engines": [info.to_dict() for info in infos],
                "plugin_errors": services.registry.plugin_errors,
            }
        )
        return
    rows = [
        [
            info.adapter.name,
            info.adapter.display_name,
            info.adapter.api_protocol,
            info.adapter.default_image,
            info.installed_image or "not installed",
        ]
        for info in infos
    ]
    table(["ENGINE", "DISPLAY", "API", "DEFAULT IMAGE", "INSTALLED"], rows)
    for error in services.registry.plugin_errors:
        typer.echo(f"WARNING [adapter_plugin]: {error}", err=True)


@command("list")
@guarded
def list_command(
    ctx: typer.Context,
    json_mode: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.", metavar="")
    ] = False,
) -> None:
    """List deployments recorded in the local state registry."""
    records = list_deployments(_context(ctx).services)
    if json_mode:
        json_output(
            {
                "schema_version": 1,
                "deployments": [
                    {
                        "name": record.name,
                        "engine": record.engine,
                        "phase": record.phase.value,
                        "endpoint_url": record.endpoint_url,
                        "image": record.image,
                        "model_id": record.model_id,
                    }
                    for record in records
                ],
            }
        )
        return
    if not records:
        typer.echo(f"no deployments in {_context(ctx).state_dir}")
        return
    table(
        ["NAME", "ENGINE", "PHASE", "ENDPOINT", "IMAGE"],
        [
            [
                record.name,
                record.engine,
                record.phase.value,
                record.endpoint_url,
                shorten(record.image, 42),
            ]
            for record in records
        ],
    )


@command("install")
@guarded
def install_command(
    ctx: typer.Context,
    engine: Annotated[
        str, typer.Argument(help="Engine adapter name (vllm, sglang, triton, dynamo).")
    ],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print pull commands without Docker.", metavar="")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", help="Confirm pulling images.", metavar="")] = False,
    image: Annotated[
        str | None,
        typer.Option("--image", help="Override the image to pull for the engine."),
    ] = None,
) -> None:
    """Pull the configured image(s) for an engine and record the selection."""
    outcome = install_engine(
        _context(ctx).services,
        engine,
        image=image,
        dry_run=dry_run,
        yes=yes,
    )
    for command in outcome.commands:
        typer.echo(("would run: " if outcome.dry_run else "$ ") + command)
    if outcome.dry_run:
        typer.echo("dry run: no image was pulled and no state was written")
    else:
        typer.echo(f"installed {outcome.engine}: {outcome.primary_image}")
        typer.echo(f"recorded images: {', '.join(outcome.images)}")


@command("deploy")
@guarded
def deploy_command(
    ctx: typer.Context,
    file: Annotated[
        str | None,
        typer.Option("--file", "-f", help="InferenceDeployment YAML file.", metavar="CONFIG"),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Validate and render without Docker or state changes.", metavar=""
        ),
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="Accepted for automation symmetry.", metavar="")
    ] = False,
    name: Annotated[str | None, typer.Option("--name", help="Override metadata.name.")] = None,
    require_gpu: Annotated[
        bool,
        typer.Option(
            "--require-gpu",
            help="Fail when the requested GPU count is unavailable.",
            metavar="",
        ),
    ] = False,
) -> None:
    """Validate, render and start a deployment with Docker Compose."""
    config_path = _config_path(file)
    outcome = deploy(
        _context(ctx).services,
        config_path,
        name=name,
        dry_run=dry_run,
        yes=yes,
        require_gpu=require_gpu,
    )
    echo_issues(outcome.warnings)
    for note in outcome.plan.notes:
        typer.echo(f"NOTE: {note}", err=True)
    if dry_run:
        typer.echo(f"# deployment {outcome.record.name} ({outcome.record.engine})")
        typer.echo(
            f"# state directory (not created): {_context(ctx).state_dir / outcome.record.state_dir}"
        )
        typer.echo(render_compose_yaml(outcome.plan), nl=False)
        typer.echo("# commands that would run:")
        for command in outcome.commands:
            typer.echo(f"$ {command}")
        typer.echo("dry run: no Docker command was executed and no state was written")
        return
    typer.echo(f"deployed {outcome.record.name}")
    typer.echo(f"  engine: {outcome.record.engine}")
    typer.echo(f"  endpoint: {outcome.record.endpoint_url}")
    typer.echo(f"  health: {outcome.health.state if outcome.health else 'unknown'}")
    typer.echo(f"  model: {outcome.health.model.state if outcome.health else 'unknown'}")
    typer.echo(f"  state: {_context(ctx).state_dir / outcome.record.state_dir}")


@command("update")
@guarded
def update_command(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Deployment name.")],
    image: Annotated[
        str | None,
        typer.Option("--image", help="Override the runtime image for this update."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Render and print commands without Docker or state changes.",
            metavar="",
        ),
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="Confirm pulling and replacing the runtime.", metavar="")
    ] = False,
) -> None:
    """Update an existing deployment in place, preserving state and model caches."""
    outcome = update_deployment(
        _context(ctx).services,
        name,
        image=image,
        dry_run=dry_run,
        yes=yes,
    )
    echo_issues(outcome.warnings)
    for note in outcome.plan.notes:
        typer.echo(f"NOTE: {note}", err=True)
    if dry_run:
        typer.echo(f"# update {outcome.record.name} ({outcome.record.engine})")
        typer.echo(f"# image: {outcome.previous.image} -> {outcome.record.image}")
        typer.echo(render_compose_yaml(outcome.plan), nl=False)
        typer.echo("# commands that would run:")
        for command in outcome.commands:
            typer.echo(f"$ {command}")
        typer.echo("dry run: no Docker command was executed and no state was written")
        return
    typer.echo(f"updated {outcome.record.name}")
    typer.echo(f"  image: {outcome.record.image}")
    if outcome.record.image != outcome.previous.image:
        typer.echo(f"  previous image: {outcome.previous.image}")
    typer.echo(f"  endpoint: {outcome.record.endpoint_url}")
    typer.echo(f"  health: {outcome.health.state if outcome.health else 'unknown'}")
    typer.echo(f"  model: {outcome.health.model.state if outcome.health else 'unknown'}")
    typer.echo(f"  state: {_context(ctx).state_dir / outcome.record.state_dir}")


@command("status")
@guarded
def status_command(
    ctx: typer.Context,
    name: Annotated[str | None, typer.Argument(help="Deployment name; omit for all.")] = None,
    json_mode: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.", metavar="")
    ] = False,
) -> None:
    """Show container state, health, model readiness, endpoint and restarts."""
    outcome = status_deployments(_context(ctx).services, name)
    if json_mode:
        json_output(outcome.to_dict())
        if outcome.had_runtime_error:
            raise SystemExit(1)
        return
    if not outcome.entries:
        typer.echo("no deployments")
        return
    if name is not None:
        entry = outcome.entries[0]
        record = entry.record
        typer.echo(f"Deployment: {record.name}")
        typer.echo(f"Engine: {record.engine} ({record.adapter})")
        typer.echo(f"Image: {record.image}")
        typer.echo(f"Model: {record.model_id or 'unknown'} (served as {record.served_model_name})")
        typer.echo(f"Phase: {record.phase.value}; containers: {entry.container_state}")
        typer.echo(f"Endpoint: {record.endpoint_url}")
        typer.echo(f"Metrics: {record.metrics_url or 'not published'}")
        typer.echo(f"Health: {entry.health.state} — {entry.health.detail}")
        typer.echo(f"Model readiness: {entry.health.model.state} — {entry.health.model.detail}")
        restarts = entry.restart_count if entry.restart_count is not None else "unknown"
        typer.echo(f"Restart count: {restarts}")
        if entry.recent_errors:
            typer.echo("Recent errors:")
            for line in entry.recent_errors:
                typer.echo(f"  {line}")
        else:
            typer.echo("Recent errors: none detected")
        if entry.error:
            typer.echo(f"Error: {entry.error}", err=True)
            raise SystemExit(1)
        return
    table(
        ["NAME", "ENGINE", "CONTAINERS", "HEALTH", "MODEL", "ENDPOINT"],
        [
            [
                entry.record.name,
                entry.record.engine,
                entry.container_state,
                entry.health.state,
                entry.health.model.state,
                entry.record.endpoint_url,
            ]
            for entry in outcome.entries
        ],
    )
    if outcome.had_runtime_error:
        raise SystemExit(1)


@command("logs")
@guarded
def logs_command(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Deployment name.")],
    tail: Annotated[int, typer.Option("--tail", help="Number of lines per service.")] = 200,
    follow: Annotated[
        bool, typer.Option("--follow", help="Stream until interrupted.", metavar="")
    ] = False,
) -> None:
    """Stream redacted Docker Compose logs."""
    for line in deployment_logs(_context(ctx).services, name, tail=tail, follow=follow):
        typer.echo(line)


@command("restart")
@guarded
def restart_command(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Deployment name.")],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print commands only.", metavar="")
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="Confirm restarting containers.", metavar="")
    ] = False,
) -> None:
    """Restart a deployment and wait for it to become ready."""
    outcome = restart_deployment(_context(ctx).services, name, dry_run=dry_run, yes=yes)
    if dry_run:
        for command in outcome.commands:
            typer.echo(("would run: " if outcome.dry_run else "$ ") + command)
        return
    typer.echo(f"restarted {outcome.record.name}")
    typer.echo(f"  health: {outcome.health.state if outcome.health else 'unknown'}")


@command("stop")
@guarded
def stop_command(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Deployment name.")],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print commands only.", metavar="")
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="Confirm stopping containers.", metavar="")
    ] = False,
) -> None:
    """Stop containers while preserving state and model caches."""
    outcome = stop_deployment(_context(ctx).services, name, dry_run=dry_run, yes=yes)
    if dry_run:
        for command in outcome.commands:
            typer.echo(("would run: " if outcome.dry_run else "$ ") + command)
        return
    typer.echo(f"stopped {outcome.record.name}")


@command("remove")
@guarded
def remove_command(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Deployment name.")],
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print commands only.", metavar="")
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", help="Confirm removing containers and state.", metavar="")
    ] = False,
    keep_state: Annotated[
        bool, typer.Option("--keep-state", help="Keep generated state files.", metavar="")
    ] = False,
) -> None:
    """Remove containers after checking shared cache and port references."""
    outcome = remove_deployment(
        _context(ctx).services,
        name,
        dry_run=dry_run,
        yes=yes,
        keep_state=keep_state,
    )
    if dry_run:
        for command in outcome.commands:
            typer.echo(("would run: " if outcome.dry_run else "$ ") + command)
        return
    typer.echo(f"removed {outcome.record.name}")
    if keep_state:
        typer.echo("state files preserved by --keep-state")


@command("health")
@guarded
def health_command(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Deployment name.")],
    json_mode: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.", metavar="")
    ] = False,
) -> None:
    """Run container, HTTP health and model-readiness checks."""
    outcome = status_deployments(_context(ctx).services, name)
    if not outcome.entries:
        raise OperationError(f"deployment not found: {name}")
    entry = outcome.entries[0]
    if json_mode:
        json_output(
            {
                "schema_version": 1,
                "name": entry.record.name,
                "endpoint_url": entry.record.endpoint_url,
                "health": entry.health.to_dict(),
                "containers": [container.to_dict() for container in entry.containers],
                "error": entry.error,
            }
        )
    else:
        typer.echo(f"{entry.record.name}: {entry.health.state}")
        for check in entry.health.checks:
            latency = f" ({check.latency_ms} ms)" if check.latency_ms is not None else ""
            typer.echo(f"  {check.name}: {check.state} — {check.detail}{latency}")
        typer.echo(f"  model: {entry.health.model.state} — {entry.health.model.detail}")
        if entry.error:
            typer.echo(f"  error: {entry.error}", err=True)
    if entry.error is not None or entry.health.state == "error":
        raise SystemExit(1)
    if entry.health.state in {"warning", "unknown"}:
        raise SystemExit(2)


@command("validate")
@guarded
def validate_command(
    ctx: typer.Context,
    file: Annotated[
        str | None,
        typer.Option("--file", "-f", help="InferenceDeployment YAML file.", metavar="CONFIG"),
    ] = None,
    json_mode: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.", metavar="")
    ] = False,
    require_gpu: Annotated[
        bool, typer.Option("--require-gpu", help="Treat missing GPUs as an error.", metavar="")
    ] = False,
    check_image: Annotated[
        bool,
        typer.Option("--check-image", help="Check image manifests without pulling.", metavar=""),
    ] = False,
) -> None:
    """Validate configuration, adapter rules and optional host capabilities."""
    config_path = _config_path(file)
    loaded = load_deployment(config_path)
    outcome = validate_deployment(
        loaded,
        _context(ctx).services,
        ValidationOptions(require_gpu=require_gpu, check_image=check_image),
    )
    report = outcome.report
    if json_mode:
        payload = report.to_dict()
        payload.update(
            {
                "schema_version": 1,
                "config": str(loaded.path),
                "name": loaded.deployment.metadata.name,
                "engine": loaded.deployment.spec.engine,
                "adapter": outcome.adapter.name,
                "api_protocol": outcome.adapter.api_protocol,
            }
        )
        json_output(payload)
    else:
        typer.echo(f"{loaded.path}: {'valid' if not report.has_errors else 'invalid'}")
        for issue in report.issues:
            typer.echo(issue_line(issue))
        typer.echo(
            f"summary: {len(report.errors)} error(s), {len(report.warnings)} warning(s), "
            f"{len(report.infos)} info"
        )
    if report.has_errors:
        raise SystemExit(4 if report.unsupported else 3)
    if report.has_warnings:
        raise SystemExit(2)


@command("render")
@guarded
def render_command(
    ctx: typer.Context,
    file: Annotated[
        str | None,
        typer.Option("--file", "-f", help="InferenceDeployment YAML file.", metavar="CONFIG"),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            help="Write compose.yaml, deployment.yaml and metadata.json to DIR.",
            metavar="DIR",
        ),
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Print YAML and write nothing.", metavar="")
    ] = False,
) -> None:
    """Render a deployment to a Docker Compose v2 document."""
    if dry_run and output is not None:
        raise ConfigurationError("--dry-run and --output are mutually exclusive")
    config_path = _config_path(file)
    outcome = render_deployment(config_path, _context(ctx).services)
    echo_issues(outcome.warnings)
    for note in outcome.plan.notes:
        typer.echo(f"NOTE: {note}", err=True)
    if output is not None and not dry_run:
        files = write_render_artifacts(outcome, output)
        for path in files:
            typer.echo(str(path))
        return
    typer.echo(outcome.compose_yaml, nl=False)


@command("templates")
@guarded
def templates_command(
    ctx: typer.Context,
    engine: Annotated[str | None, typer.Argument(help="Filter by engine adapter.")] = None,
    json_mode: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON.", metavar="")
    ] = False,
) -> None:
    """List tested deployment templates shipped with the package."""
    infos = list_templates(_context(ctx).services, engine)
    if json_mode:
        json_output(
            {
                "schema_version": 1,
                "templates": [
                    {
                        "engine": info.engine,
                        "name": info.name,
                        "path": str(info.path),
                        "description": info.description,
                    }
                    for info in infos
                ],
            }
        )
        return
    if not infos:
        typer.echo("no templates found")
        return
    table(
        ["TEMPLATE", "PATH", "DESCRIPTION"],
        [[info.name, str(info.path), info.description] for info in infos],
    )


@command("demo")
@guarded
def demo_command() -> None:
    """Run a deterministic lifecycle demo with fake Docker, HTTP and GPU doubles."""
    run_demo(typer.echo)


def main() -> None:
    configure_logging()
    if hasattr(signal, "SIGTERM"):
        with contextlib.suppress(OSError, ValueError):
            signal.signal(signal.SIGTERM, _termination_handler)
    try:
        app(standalone_mode=False)
    except SystemExit:
        raise
    except typer.TyperException as exc:
        typer.echo(f"error: {exc.format_message()}", err=True)
        raise SystemExit(3) from None
    except KeyboardInterrupt:
        typer.echo("interrupted", err=True)
        raise SystemExit(130) from None
    except RuntimeManagerError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise SystemExit(_exit_code(exc)) from None


def _termination_handler(signum: int, frame: object) -> None:
    del signum, frame
    raise KeyboardInterrupt
