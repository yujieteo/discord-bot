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

The bot also needs a local model server with the OpenAI chat API, such as llama.cpp.
It calls `http://127.0.0.1:8080` by default. Set `LLM_URL` to change that.
Voice replies and pictures need one more setup step each: see [docs/kokoro-worker.md](docs/kokoro-worker.md) and [docs/image-worker.md](docs/image-worker.md).

## Versions

`flake.lock` pins nixpkgs, and with it Python and the Python packages. Run `nix flake update` to move the pin.

Tags named `vYYYY.MM.DD` mark the state of `main` on that date. They do not show the live version.

The bot reports its version as the short commit hash and date, not as a tag.
