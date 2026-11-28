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

## Develop

Run all tests:

```sh
nix develop --command python -m unittest discover -s tests -t .
```

Run one test file, class or test by its dotted name, such as `tests.test_phases.SplashPhaseTests`:

```sh
nix develop --command python -m unittest tests.test_phases.SplashPhaseTests
```

`build_bot()` opens the live database at `~/.local/share/discord-bot/bot.db` unless `DISCORD_BOT_DB` names another file.
Set `DISCORD_BOT_DB` to a scratch file before a test or script calls `build_bot()`.

If you change the steps of a game, update [docs/state-machines.md](docs/state-machines.md) in the same change.

CI (`.github/workflows/checks.yml`) checks every `*.py` file with `ruff check`, `ruff format --check` and `basedpyright` targeting Python 3.13 (Python 3.12 under `speech/`), and enforces three extra rules: no comments in `*.py` files, at most 35 lines per function, and at most 350 lines per file.

## Versions

`flake.lock` pins nixpkgs, and with it Python and the Python packages. Run `nix flake update` to move the pin.

Tags named `vYYYY.MM.DD` mark the state of `main` on that date. They do not show the live version.

The bot reports its version as the short commit hash and date, not as a tag.
`?about` uses `CAPYSLOP_VERSION` when it is set. `run.sh` sets it.
When it is not set, the bot asks git for the last commit of the checkout that holds its code.
If git is missing or fails, the version is "unknown".
