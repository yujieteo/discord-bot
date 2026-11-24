#!/bin/sh
# Blocks a shell command that runs Python and calls build_bot without a scratch database.
# build_bot opens the live database unless DISCORD_BOT_DB names another file.
set -u

if ! command -v jq >/dev/null 2>&1; then
  echo "Blocked: this hook needs jq to read the command." >&2
  exit 2
fi

command_text="$(jq -r '.tool_input.command // ""')"

case "$command_text" in
  *build_bot*) ;;
  *) exit 0 ;;
esac
case "$command_text" in
  *python*) ;;
  *) exit 0 ;;
esac

live_path="$HOME/.local/share/discord-bot/bot.db"

is_scratch() {
  value="$(printf '%s' "$1" | sed -e "s/^[\"']//" -e "s/[\"']\$//" -e "s#^~#$HOME#" -e "s#^\\\$HOME#$HOME#" -e "s#^\\\${HOME}#$HOME#")"
  [ -n "$value" ] && [ "$value" != "$live_path" ]
}

assigned="$(printf '%s\n' "$command_text" | sed -n 's/.*DISCORD_BOT_DB=\([^[:space:]]*\).*/\1/p' | head -n 1)"
case "$command_text" in
  *DISCORD_BOT_DB=*)
    if is_scratch "$assigned"; then
      exit 0
    fi
    ;;
  *)
    if is_scratch "${DISCORD_BOT_DB:-}"; then
      exit 0
    fi
    ;;
esac

echo "Blocked: build_bot opens the live database at $live_path." >&2
echo "Set DISCORD_BOT_DB to a scratch file in the same command, for example DISCORD_BOT_DB=\"\$(mktemp -d)/bot.db\"." >&2
exit 2
