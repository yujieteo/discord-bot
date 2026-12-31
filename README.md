# discord-bot

A Discord bot, with architecture and operational notes in [docs/architecture.md](docs/architecture.md) and [docs](docs).

## Run

Install Nix with flakes turned on. Then put the bot token in its file and start the bot:

```sh
mkdir -p ~/.config/discord-bot
printf '%s' 'YOUR_TOKEN' > ~/.config/discord-bot/token
chmod 600 ~/.config/discord-bot/token
./run.sh
```

For non-Nix Ubuntu/Debian deployments on Oracle Cloud (ARM64 Ampere A1 or x86_64 E2.1.Micro), see [docs/oracle-deploy.md](docs/oracle-deploy.md). Run `scripts/doctor.py` to verify tokens, SQLite, Opus/FFmpeg, and optional workers before starting the bot.

The bot also needs a local model server with the OpenAI chat API, such as llama.cpp (or Gemini fallback via `GEMINI_API_KEY`).
It calls `http://127.0.0.1:8080` by default. Set `LLM_URL` to change that.
Voice replies and pictures need one more setup step each: see [docs/kokoro-worker.md](docs/kokoro-worker.md) and [docs/image-worker.md](docs/image-worker.md).

## Develop

Run all tests:

```sh
nix develop --command python -m unittest discover -s tests -t .
```

Run one test file, class or test by its dotted name, such as `tests.test_architecture`:

```sh
nix develop --command python -m unittest tests.test_architecture
```

Run the full architecture & zero-slop check:

```sh
nix develop --command python scripts/check_architecture.py --check --report
```

`build_bot()` opens the live database at `~/.local/share/discord-bot/bot.db` unless `DISCORD_BOT_DB` names another file.
Set `DISCORD_BOT_DB` to a scratch file before a test or script calls `build_bot()`.

If you change the steps of a game, update [docs/state-machines.md](docs/state-machines.md) in the same change.

## Wordle solver

`?wordle`, `?wordle_analyse`, and `?capywordle` use the native C++20 NEON/AVX2 exact minisum solver (`friendbot/_wordle_exact.cpp` -> `libcapywordle`, wrapped with a two-tier memory/disk cache in `friendbot/wordle_exact.py`) together with the packaged decision trees in `wordle/trees.zip` and `wordle/manifest.json`.

Last synced from `yujieteo/wordle-solver` on `2026-12-16` (NYT dictionary snapshot `2026-06-03`): 4 dictionaries (`nyt-3209`, `nyt-2983`, `orig-2315`, `all-14855`) and 115 verified trees, including 29 proven-exact minisum trees (100% proven exact worst-case max and best average ≤ 6 across all 14,855 starters on all three curated dictionaries, including `nyt-3209` Hard max = 6 [`0/14,855` in 5] and `TARSE` 3.68713), exact max-6 Normal trees (`TARNS`, `LANTS`, `LARNT`) + proven Normal `Avg ∈ [3.75160, 4.10104]` + proven Hard max `∈ [7, 9]` (verified max-9 `CLAMP`/`TRUMP`/`CHOMP`) + proven Hard `Avg ∈ [3.80828, 4.44719]` on all 14,855 words, and 10 audited Bellman `P(<=4)` trees. All 23 exhaustive proof certificates and 134 SHA-256 checksums live in `yujieteo/wordle-solver` at `proofs/PROOF_SUMMARY.md`.

CI (`.github/workflows/checks.yml`) checks every `*.py` file with `ruff check`, `ruff format --check` and `basedpyright` targeting Python 3.13 (Python 3.12 under `speech/`).

## Versions

`flake.lock` pins nixpkgs, and with it Python and the Python packages. Run `nix flake update` to move the pin.

Tags named `vYYYY.MM.DD` mark the state of `main` on that date. They do not show the live version.

The bot reports its version as the short commit hash and date, not as a tag.
`?about` uses `CAPYSLOP_VERSION` when it is set. `run.sh` sets it.
When it is not set, the bot asks git for the last commit of the checkout that holds its code.
If git is missing or fails, the version is "unknown".
