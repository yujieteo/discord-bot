#!/usr/bin/env bash
set -eu
TOKEN_FILE="${HOME}/.config/discord-bot/token"
if [[ ! -f "${TOKEN_FILE}" ]]; then
  cat >&2 <<MSG
Token file missing: ${TOKEN_FILE}
Create it:
  mkdir -p ~/.config/discord-bot
  printf '%s' 'YOUR_TOKEN' > ~/.config/discord-bot/token
  chmod 600 ~/.config/discord-bot/token
MSG
  exit 1
fi
DISCORD_TOKEN="$(cat "${TOKEN_FILE}")"
export DISCORD_TOKEN
exec nix develop "$(dirname "$0")" -c python "$(dirname "$0")/bot.py"
