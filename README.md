# discord-bot

Basic discord.py bot with one `/ping` command that replies "pong".

1. Create the application and token in the Discord developer portal.
2. Save the token (outside the repository):
   `mkdir -p ~/.config/discord-bot && printf '%s' 'TOKEN' > ~/.config/discord-bot/token && chmod 600 ~/.config/discord-bot/token`
3. Run: `./run.sh`
4. Check: `nix develop -c ./scripts/check.sh` (ruff, pyright strict, no comments).

## Commands (prefix `?`)

- `?8ball <question>`: random custom answer.
- `?8ball add <answer>`, `?8ball remove <answer>`, `?8ball list`: owner only (the Discord application owner).
- `?choose <option>, <option>, ...`: pick one option.
- `?roll <count>d<sides>`: count 1-100, sides 2-1000; shows each result and the total.
- `?award @friend <award name>`: give an award. `?unaward @friend <award name>`: the sender removes their own award, the owner removes any.
- `?duel @friend`: immediate duel, scores 1-100. Self-duels and bots are rejected.
- `?profile @friend`: awards, wins, losses and draws.
- `?ask <text>`: chat with capyslop, a capybara, through a local LLM at `LLM_URL` (default `http://127.0.0.1:8080`, llama.cpp `llama-server`). Reply to a capyslop answer to continue (up to 6 messages, nothing stored). One question runs at a time; waiting ones get a ⏳ reaction.

## Setup notes

- Enable the **Message Content Intent** in the developer portal: Bot, Privileged Gateway Intents.
- Data is stored in SQLite at `DISCORD_BOT_DB` (default `~/.local/share/discord-bot/bot.db`, created on first start, outside the repository).
- Layout: `bot.py` is the entry point. `friendbot/` has one module per feature plus `storage.py`. Tests are in `tests/`.
