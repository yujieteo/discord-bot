#!/bin/sh
# Blocks a shell command that runs Python and calls build_bot without a scratch database.
# build_bot opens the live database unless DISCORD_BOT_DB names another file.
set -u

if ! command -v jq >/dev/null 2>&1; then
  echo "Blocked: this hook needs jq to read the command." >&2
  exit 2
fi

if ! command_text="$(jq -r 'if (.tool_input.command | type) == "string" then .tool_input.command else error("missing command") end' 2>/dev/null)"; then
  echo "Blocked: this hook could not read the command." >&2
  exit 2
fi

case "$command_text" in
  *build_bot*) ;;
  *) exit 0 ;;
esac

live_path="$HOME/.local/share/discord-bot/bot.db"

normalize_path() {
  printf '%s' "$1" | sed \
    -e "s/^[\"']//" \
    -e "s/[\"']\$//" \
    -e "s#^~#$HOME#" \
    -e "s#^\\\$HOME#$HOME#" \
    -e "s#^\\\${HOME}#$HOME#" \
    -e 's#/\./#/#g' \
    -e 's#//*#/#g'
}

is_scratch() {
  value="$(normalize_path "$1")"
  [ -n "$value" ] && [ "$value" != "$live_path" ]
}

# Split compound commands on ;, &&, ||, | and newlines so an inline assignment
# on an earlier command (e.g. `DISCORD_BOT_DB=/tmp/x echo ok && python ...`)
# does not satisfy a later build_bot call.
exported_db="${DISCORD_BOT_DB:-}"
parts="$(printf '%s\n' "$command_text" | sed -e 's/&&/\n/g' -e 's/||/\n/g' -e 's/[;|]/\n/g')"

old_ifs=$IFS
IFS='
'
for part in $parts; do
  IFS=$old_ifs
  case "$part" in
    *"unset"*"DISCORD_BOT_DB"*)
      exported_db=""
      ;;
  esac
  case "$part" in
    *"export"*"DISCORD_BOT_DB="*)
      val="$(printf '%s\n' "$part" | sed -n 's/.*DISCORD_BOT_DB=\([^[:space:]]*\).*/\1/p' | head -n 1)"
      exported_db="$val"
      ;;
  esac
  case "$part" in
    *build_bot*)
      case "$part" in
        *python*|*uv*|*pytest*)
          inline_db="$(printf '%s\n' "$part" | sed -n 's/.*DISCORD_BOT_DB=\([^[:space:]]*\).*/\1/p' | head -n 1)"
          case "$part" in
            *DISCORD_BOT_DB=*)
              if ! is_scratch "$inline_db"; then
                echo "Blocked: build_bot opens the live database at $live_path." >&2
                echo "Set DISCORD_BOT_DB to a scratch file in the same command, for example DISCORD_BOT_DB=\"\$(mktemp -d)/bot.db\"." >&2
                exit 2
              fi
              ;;
            *)
              if ! is_scratch "$exported_db"; then
                echo "Blocked: build_bot opens the live database at $live_path." >&2
                echo "Set DISCORD_BOT_DB to a scratch file in the same command, for example DISCORD_BOT_DB=\"\$(mktemp -d)/bot.db\"." >&2
                exit 2
              fi
              ;;
          esac
          ;;
      esac
      ;;
  esac
done
IFS=$old_ifs
exit 0
