# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.1.x | yes |
| < 0.1.0 | no |

## Reporting a vulnerability

Please do not disclose vulnerabilities or secrets in a public issue. Use a
private GitHub security advisory:

<https://github.com/oasabdul/inference-runtime-manager/security/advisories/new>

Include:

- the affected `inference-runtime version`;
- a minimal reproducer without real tokens, prompts or model data;
- the observed and expected behaviour;
- the impact and any suggested mitigation.

You will receive an acknowledgement and a coordinated disclosure timeline.
Please rotate any credential that may have been exposed before reporting.

## Security properties

- Secrets are read from the environment and kept as references in generated
  Compose files; no `HF_TOKEN`, NGC token or API key is logged.
- Docker is invoked with argument vectors, not a shell.
- State uses atomic writes, file locking and restrictive permissions.
- Health probes do not log response bodies.
- Log output is redacted for common token/header patterns.

## Limitations

See [`docs/security.md`](docs/security.md). The CLI assumes a trusted operator
and a root-equivalent Docker socket. It is not a multi-tenant security
boundary, and upstream engine authentication, image vulnerability management
and network policy remain deployment responsibilities.