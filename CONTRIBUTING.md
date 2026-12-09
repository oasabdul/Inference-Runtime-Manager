# Contributing

Thanks for helping improve `inference-runtime-manager`.

## Development setup

```bash
uv venv
uv pip install -e '.[dev]'
uv run inference-runtime version
```

Python 3.11+ is required. Docker/GPU are not required for the default test
suite.

## Pre-commit hooks (optional)

The repository ships a `.pre-commit-config.yaml` with `ruff` and
`ruff-format`. Install the hooks once per clone to run the same checks before
each commit:

```bash
uv pip install pre-commit
uv run pre-commit install
uv run pre-commit run --all-files
```

Pre-commit is not a required dependency and CI does not depend on it. Use
`uv run pre-commit run --all-files` to check the whole tree without committing.

## Before opening a pull request

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
uv run inference-runtime demo
```

For template changes, also:

```bash
uv run inference-runtime render -f templates/<engine>/<file>.yaml --dry-run
uv run inference-runtime validate -f templates/<engine>/<file>.yaml
```

`validate` may return 2 for a GPU warning on a non-GPU machine; that is
expected. Do not suppress real warnings.

## What to contribute

- New adapters via the `RuntimeAdapter` interface and
  `pai.runtime_adapters` entry point group.
- New tested templates for engines/versions already supported.
- Bug fixes with regression tests.
- Documentation and troubleshooting improvements.
- Deterministic tests for lifecycle, validation, state and redaction.

Keep engine-specific logic in `adapters/`. Do not add `if engine == ...` branches
to application use cases. If you need a new external effect, define a port and
an injectable implementation/fake so tests stay hardware-free.

## Adapter contributions

1. Implement validation, `render_compose` and `probe`.
2. Declare images, install images and published host ports.
3. Add a template under `templates/<engine>/`.
4. Verify every flag and endpoint against the pinned upstream source. Record
   the tested version in comments/docs. Do not invent flags or capabilities.
5. Add contract/rendering tests and, where relevant, a fake Docker lifecycle
   test.
6. Document prerequisites and limitations in `docs/adapters.md`.

For an out-of-tree adapter, see `examples/custom-adapter/`. No core changes are
required to register it.

## State and compatibility

- Registry/state JSON is schema version 1. Adding optional fields is fine;
  removing/renaming requires a migration and a clear error.
- Generated Compose is not a stable public API, but `status --json` and
  `health --json` are integration interfaces. Additive fields are preferred.
- Adapter interface changes should be documented and, where breaking, versioned
  per the collection conventions.

## Documentation

Update as applicable:

- `README.md`
- `docs/`
- `CHANGELOG.md` (Keep a Changelog format)
- `VERSION` and `pyproject.toml` for releases

## Security

Never commit secrets, tokens, real `.env` files, prompts or completions. Use
placeholders in tests. Redact logs in bug reports. Report vulnerabilities via a
private GitHub security advisory (see `SECURITY.md`).

## Commit and release style

- Small, focused commits with imperative messages.
- Tests and docs in the same change.
- `0.1.0` is the initial release. Tags use `v0.1.0`.
- Do not create remotes, push, or modify global Git configuration as part of
  this repository's automated tasks.

## Licence

By contributing, you agree that your contribution is licensed under the
Apache License 2.0.