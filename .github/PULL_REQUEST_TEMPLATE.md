## Summary

Describe the problem and the change in a few sentences.

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Adapter or template change
- [ ] Documentation
- [ ] Refactor or internal cleanup
- [ ] CI, packaging or tooling

## Related issue

Closes #

## What changed

- 
- 

## How it was tested

List the commands you ran and any manual checks. Docker and GPU tests are
optional for contributors without that hardware; say so if you skipped them.

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run pytest -m "not integration and not gpu" -q
```

- [ ] Unit tests pass without Docker or a GPU
- [ ] `inference-runtime demo` completes
- [ ] New or changed behavior has a regression test
- [ ] Templates render with `inference-runtime render -f ... --dry-run`

## Checklist

- [ ] Engine-specific logic stays in `adapters/`, not in application lifecycle code
- [ ] New external effects go through an injectable port and have a fake for tests
- [ ] Public JSON fields and state schema changes are additive or documented
- [ ] Documentation is updated (`README.md`, `docs/`, adapter notes)
- [ ] `CHANGELOG.md` has an entry for user-visible code or test changes
- [ ] No secrets, tokens, prompts, completions or real `.env` files are included

## Adapter changes (if applicable)

- Engine and pinned upstream version:
- Flags or endpoints verified against upstream source:
- Template path:
- Prerequisites and limitations documented in `docs/adapters.md`:

## Notes for reviewers

Anything risky, incomplete or worth a second look.
