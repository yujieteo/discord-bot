#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
assets=${KOKORO_ASSETS:-${HOME}/.local/share/kokoro}
export UV_PROJECT_ENVIRONMENT="${assets}/runtime"
export UV_PYTHON
UV_PYTHON=$(command -v python3.12)
exec uv run --project speech --frozen --no-sync python speech/worker.py --assets "${assets}" "$@"
