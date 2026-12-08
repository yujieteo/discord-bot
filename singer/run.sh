#!/usr/bin/env bash
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SOULX_HOME="${SOULX_HOME:-${HOME}/.local/share/discord-bot/soulx-singer}"
PYTHON="${SOULX_HOME}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  echo "SoulX-Singer venv not found at ${PYTHON}" >&2
  exit 1
fi
export SOULX_REPO="${SOULX_REPO:-${SOULX_HOME}/repo}"
export NLTK_DATA="${NLTK_DATA:-${SOULX_HOME}/nltk_data}"
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/ssl/certs/ca-bundle.crt}"
exec "${PYTHON}" "${ROOT}/singer/worker.py" "$@"
