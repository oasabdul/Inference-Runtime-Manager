#!/usr/bin/env bash
# Deterministic demo: no Docker daemon, no image pull, no NVIDIA GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "== version =="
uv run inference-runtime version

echo
echo "== engines =="
uv run inference-runtime engines

echo
echo "== templates =="
uv run inference-runtime templates

echo
echo "== render every template with --dry-run =="
for file in templates/*/*.yaml; do
  echo "rendering $file"
  uv run inference-runtime render -f "$file" --dry-run > /dev/null
done

echo
echo "== lifecycle demo (fake Docker/HTTP/GPU) =="
uv run inference-runtime demo

echo
echo "== local state (demo uses a temporary directory) =="
DEMO_STATE="$(mktemp -d "${TMPDIR:-/tmp}/pai-runtime-state.XXXXXX")"
trap 'rm -rf "$DEMO_STATE"' EXIT
uv run inference-runtime --state-dir "$DEMO_STATE" list --json