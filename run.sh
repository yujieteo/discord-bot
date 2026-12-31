#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"

load_env_file() {
  local env_file="$1"
  if [[ -f "${env_file}" && -r "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
    return 0
  fi
  return 1
}

if [[ -n "${CAPYSLOP_ENV_FILE:-}" ]]; then
  if ! load_env_file "${CAPYSLOP_ENV_FILE}"; then
    echo "Environment file missing or unreadable: ${CAPYSLOP_ENV_FILE}" >&2
    exit 1
  fi
elif ! load_env_file "${ROOT}/.env"; then
  load_env_file "${HOME}/.config/discord-bot/capyslop.env" || true
fi

if [[ -z "${DISCORD_TOKEN:-}" ]]; then
  TOKEN_FILE="${HOME}/.config/discord-bot/token"
  if [[ ! -f "${TOKEN_FILE}" ]]; then
    cat >&2 <<MSG
DISCORD_TOKEN is not set and token file is missing: ${TOKEN_FILE}
Either export DISCORD_TOKEN, configure .env / ~/.config/discord-bot/capyslop.env, or create:
  mkdir -p ~/.config/discord-bot
  printf '%s' 'YOUR_TOKEN' > ~/.config/discord-bot/token
  chmod 600 ~/.config/discord-bot/token
MSG
    exit 1
  fi
  DISCORD_TOKEN="$(tr -d '\r\n' < "${TOKEN_FILE}")"
  export DISCORD_TOKEN
fi

if [[ -z "${CAPYSLOP_VERSION:-}" ]]; then
  CAPYSLOP_VERSION="$("${ROOT}/scripts/git-version" "${ROOT}")"
  export CAPYSLOP_VERSION
fi

if [[ -z "${CAPYSLOP_NO_NIX:-}" ]] && command -v nix >/dev/null 2>&1; then
  exec nix develop "${ROOT}" -c python "${ROOT}/bot.py"
fi

if [[ -x "${ROOT}/.venv/bin/python" ]]; then
  exec "${ROOT}/.venv/bin/python" "${ROOT}/bot.py"
fi

if command -v python3 >/dev/null 2>&1; then
  exec python3 "${ROOT}/bot.py"
fi

echo "No Python runtime found. Install nix or run ./deploy/oracle/install.sh to create .venv." >&2
exit 1
