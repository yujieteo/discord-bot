# discord-bot

Basic discord.py bot with one `/ping` command that replies "pong".

1. Create the application and token in the Discord developer portal.
2. Save the token (outside the repository):
   `mkdir -p ~/.config/discord-bot && printf '%s' 'TOKEN' > ~/.config/discord-bot/token && chmod 600 ~/.config/discord-bot/token`
3. Run: `./run.sh`
4. Check: `nix develop -c ./scripts/check.sh` (ruff, pyright strict, no comments).
