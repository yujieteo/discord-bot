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
- `?duel @friend`: immediate HP fight. Both start at 100 HP, a random friend attacks first, each attack deals 0-20 damage (0 is a miss), and the fight ends at 0 HP. It records wins, losses and the rivalry of the pair. Self-duels and bots are rejected.
- `?profile @friend`: wins, losses, rivalries, missions, boss kills, court verdict counts, death marks and awards.
- `?mission`: the bot sends you today's secret mission by DM. `?mission add <text>`, `?mission remove <id>`, `?mission list`: owner only.
- `?claim`: claim today's mission, once per day (also when rejected). The day resets at 00:00 Asia/Singapore. The bot picks a witness (a friend who used the bot before, else any member), who approves or rejects with buttons within 24 hours. An approved claim gives 1 mission credit.
- `?court @defendant <claim>`: open a case. The defendant answers with `?defend <one sentence>` within 10 minutes (else "The defendant gave no defence."). The local model judges: `NOT GUILTY`, `GUILTY` or `GUILTY DEATH PENALTY` with an explanation of at most 2 sentences. A death penalty gives a fictional execution message and a death mark. Open cases are kept in memory and are lost on restart.
- `?boss`: boss HP, next number and top damage. `?boss start [hp]`: owner only, default 1000 HP. `?hitboss <number>`: in any channel, the next number (starting at 1) deals that much damage. A wrong number or 2 counts in a row from the same friend resets the next number to 1; damage stays. The friend with the last count gets a boss kill.
- `?ask <text>`: chat with capyslop, a capybara, through a local LLM at `LLM_URL` (default `http://127.0.0.1:8080`, llama.cpp `llama-server`). Reply to a capyslop answer to continue (up to 6 messages, nothing stored). One question runs at a time; waiting ones get a ⏳ reaction.

## Setup notes

- Enable the **Message Content Intent** and the **Server Members Intent** in the developer portal: Bot, Privileged Gateway Intents.
- Data is stored in SQLite at `DISCORD_BOT_DB` (default `~/.local/share/discord-bot/bot.db`, created on first start, outside the repository).
- Layout: `bot.py` is the entry point. `friendbot/` has one module per feature plus `storage.py`. Tests are in `tests/`.
