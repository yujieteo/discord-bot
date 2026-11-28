#!/usr/bin/env python3
"""Refuse Bash calls that invoke build_bot without a scratch DISCORD_BOT_DB."""

import json
import os
import shlex
import sys
from pathlib import Path

PUNCTUATION = set(";&|()<>")
PYTHON_RUNNERS = {"python", "python3", "uv", "pytest"}


def tokenize(text: str) -> list[str]:
    text = text.replace("\n", " ; ")
    try:
        lexer = shlex.shlex(text, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return text.split()


def split_commands(words: list[str]) -> list[list[str]]:
    cmds: list[list[str]] = [[]]
    for word in words:
        if set(word) <= PUNCTUATION:
            cmds.append([])
        else:
            cmds[-1].append(word)
    return [c for c in cmds if c]


def is_scratch_db(value: str | None) -> bool:
    if not value:
        return False
    live = (Path.home() / ".local/share/discord-bot/bot.db").resolve()
    expanded = os.path.expandvars(str(Path(value).expanduser()))
    if "$(" in expanded or "`" in expanded:
        return True
    try:
        return Path(expanded).resolve() != live
    except OSError:
        return False


def inline_db_env(cmd: list[str]) -> str | None:
    db: str | None = None
    for word in cmd:
        if word.startswith("DISCORD_BOT_DB="):
            db = word.split("=", 1)[1]
        elif "=" in word and word.split("=", 1)[0].isidentifier():
            continue
        else:
            break
    return db


def runs_build_bot(cmd: list[str]) -> bool:
    if "build_bot" not in " ".join(cmd):
        return False
    return any(
        Path(word).name in PYTHON_RUNNERS or any(r in word for r in PYTHON_RUNNERS)
        for word in cmd
    )


def check(command_text: str) -> bool:
    if "build_bot" not in command_text:
        return True
    exported_db = os.environ.get("DISCORD_BOT_DB")
    for cmd in split_commands(tokenize(command_text)):
        if cmd[0] == "unset" and "DISCORD_BOT_DB" in cmd[1:]:
            exported_db = None
            continue
        if cmd[0] == "export":
            for arg in cmd[1:]:
                if arg.startswith("DISCORD_BOT_DB="):
                    exported_db = arg.split("=", 1)[1]
            continue
        if not runs_build_bot(cmd):
            continue
        inline_db = inline_db_env(cmd)
        effective = inline_db if inline_db is not None else exported_db
        if not is_scratch_db(effective):
            return False
    return True


def read_command() -> str | None:
    try:
        data: object = json.load(sys.stdin)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    tool_input: object = data.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    command: object = tool_input.get("command")
    return command if isinstance(command, str) else None


def main() -> int:
    command = read_command()
    if command is None:
        sys.stderr.write("Blocked: this hook could not read the command.\n")
        return 2
    if check(command):
        return 0
    live = Path.home() / ".local/share/discord-bot/bot.db"
    sys.stderr.write(
        f"Blocked: build_bot opens the live database at {live}.\n"
        "Set DISCORD_BOT_DB to a scratch file in the same command, "
        'for example DISCORD_BOT_DB="$(mktemp -d)/bot.db".\n',
    )
    return 2


if __name__ == "__main__":
    sys.exit(main())
