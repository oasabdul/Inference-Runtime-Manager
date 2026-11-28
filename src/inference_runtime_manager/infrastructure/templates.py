"""Template discovery for source checkouts and installed wheels."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from inference_runtime_manager.domain.errors import TemplateNotFoundError
from inference_runtime_manager.ports.resources import TemplateInfo


def discover_template_root(environ: dict[str, str] | None = None) -> Path:
    environ = dict(os.environ) if environ is None else environ
    candidates: list[Path] = []
    override = environ.get("PAI_RUNTIME_TEMPLATES_DIR", "").strip()
    if override:
        candidates.append(Path(override).expanduser())
    package_root = Path(__file__).resolve().parent.parent
    candidates.append(package_root / "templates")
    # Editable installs keep canonical templates at the repository root.
    candidates.append(package_root.parent.parent / "templates")
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_dir():
            return resolved
    raise TemplateNotFoundError(
        "no template directory found. Set PAI_RUNTIME_TEMPLATES_DIR to a directory "
        "containing vllm/, sglang/, triton/ and dynamo/."
    )


def _description(path: Path) -> str:
    try:
        for line in path.read_text(encoding="utf-8").splitlines()[:12]:
            stripped = line.strip()
            if stripped.lower().startswith("# description:"):
                return stripped.split(":", 1)[1].strip()
    except OSError:
        pass
    return f"{path.parent.name} template {path.stem}"


class FileTemplateCatalog:
    def __init__(self, root: Path | None = None) -> None:
        self._root = (root or discover_template_root()).resolve()

    @property
    def root(self) -> Path:
        return self._root

    def list(self, engine: str | None = None) -> Sequence[TemplateInfo]:
        if not self._root.is_dir():
            return []
        infos: list[TemplateInfo] = []
        for path in sorted(self._root.glob("*/*.yaml")):
            if not path.is_file():
                continue
            engine_name = path.parent.name
            if engine is not None and engine_name != engine:
                continue
            infos.append(
                TemplateInfo(
                    engine=engine_name,
                    name=f"{engine_name}/{path.stem}",
                    path=path.resolve(),
                    description=_description(path),
                )
            )
        return infos

    def find(self, engine: str) -> Sequence[TemplateInfo]:
        return list(self.list(engine))
