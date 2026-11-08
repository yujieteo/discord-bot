# discord-bot

A Discord bot, with design notes in [docs](docs).

## Run

Install Nix with flakes turned on. Then put the bot token in its file and start the bot:

```sh
mkdir -p ~/.config/discord-bot
printf '%s' 'YOUR_TOKEN' > ~/.config/discord-bot/token
chmod 600 ~/.config/discord-bot/token
./run.sh
```

## Versions

`flake.lock` pins nixpkgs, and with it Python and the Python packages. Run `nix flake update` to move the pin.

Tags named `vYYYY.MM.DD` mark the state of `main` on that date. They do not show the live version.

The bot reports its version as the short commit hash and date, not as a tag.
