#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
assets=${KOKORO_ASSETS:-${HOME}/.local/share/kokoro}
has_threads=0
for arg in "$@"; do
  if [[ "${arg}" == "--threads" || "${arg}" == --threads=* ]]; then
    has_threads=1
    break
  fi
done
extra_args=()
if [[ "${has_threads}" -eq 0 ]]; then
  if [[ -n "${KOKORO_THREADS:-}" ]]; then
    threads="${KOKORO_THREADS}"
  else
    cpus=$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)
    threads=$(( cpus < 2 ? cpus : 2 ))
    if [[ "${threads}" -lt 1 ]]; then
      threads=1
    fi
  fi
  extra_args=(--threads "${threads}")
fi
if [[ -x "${assets}/runtime/bin/python" ]]; then
  exec "${assets}/runtime/bin/python" speech/worker.py --assets "${assets}" "${extra_args[@]}" "$@"
fi
if [[ -x "speech/.venv/bin/python" ]]; then
  exec "speech/.venv/bin/python" speech/worker.py --assets "${assets}" "${extra_args[@]}" "$@"
fi
export UV_PROJECT_ENVIRONMENT="${assets}/runtime"
if python=$(command -v python3.12 2>/dev/null); then
  export UV_PYTHON="${python}"
else
  export UV_PYTHON="3.12"
fi
exec uv run --project speech --frozen --no-sync python speech/worker.py --assets "${assets}" "${extra_args[@]}" "$@"
