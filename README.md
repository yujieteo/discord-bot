# Capyslop (`discord-bot`)

A self-hosted Discord bot built around an interactive capybara companion, local or cloud AI chat and image generation, low-latency voice channel mixing (YouTube music, synced 60 fps web karaoke, TTS, live voice gameshows), exact Wordle and cryptic-crossword puzzles, sandboxed LaTeX/Typst maths rendering, and FTS5 reference search.

Built with `discord.py` (`>= 2.7.1`, Components V2 cards and slash commands), SQLite WAL/FTS5, and optional native C11/C++20 SIMD kernels (`AVX2`/`NEON`) with automatic pure-Python fallback.

> **Interactive Docs & Architecture Explorer:** [yujieteo.github.io/discord-bot](https://yujieteo.github.io/discord-bot/) — compiled directly from live code (`scripts/build_docs.py`) with a 10-minute reading guide, L0–L5 dependency explorer, searchable `?prefix`/`/slash` command catalogue, interactive `vc_arbiter` state-machine simulator, `.env` builder, and live verification dashboard.

## Features

All features are available through prefix commands (default `?`, configurable via `BOT_PREFIX`), slash commands (`/`), and the interactive `?menu` / `/menu` hub.

| Category | Highlights |
| --- | --- |
| **Capybara & AI** | Persistent capybara companion (`?capy`, `?givecapy`, `?wants`, `?museum`, `?capyproject`, `?remix`), multi-persona AI chat (`?ask`, `?capys`) via local OpenAI-compatible `llama-server` or Gemini fallback, and crayon-style image generation (`?draw`) via local CPU SD-Turbo or Gemini. |
| **Voice & TTS** | Local CPU Kokoro ONNX voice replies and VC TTS (`?tts`, `?choir`, `?sing`, `?parody`, `?translate`, `?skit`, `?voice`, `?filters`, `?intro`, `?autotts`), plus optional Gemini Live/REST TTS (`?super`). |
| **Music & Synced Karaoke** | YouTube music player with queues, playlists, disambiguation, and restart checkpoint/resume (`?play`, `?queue`, `?playlist`, `?loop`, `?shuffle`), synced karaoke with an in-process 60 fps WebSocket/SSE lyric stage (`?karaoke`), and live voice gameshows (`?gameshow`, `?stage`). |
| **Games & Exact Solvers** | Exact minimax/minisum Wordle solver & game analyser (`?wordle`, `?wordle_analyse`), Capybara Adversarial Wordle (`?capywordle`), adaptive single-word cryptic clues (`?cryptic`), and cooperative `Priorities` (`?priorities`). |
| **Maths, Search & Clips** | Sandboxed Typst and XeLaTeX maths rendering with interactive fault-diagnosis (`?tex`, `?typst`, `?debug`), local SQLite FTS5 + multi-source maths/reference search (`?s`), and server message/media clip archiving (`?c`, `?clip`). |

## Quick Start

### 1. Create a Discord Bot

1. Create an application and bot in the [Discord Developer Portal](https://discord.com/developers/applications).
2. Under **Bot → Privileged Gateway Intents**, enable **Message Content Intent** and **Server Members Intent**.
3. Under **OAuth2 → URL Generator**, select `bot` and `applications.commands` and grant: `View Channels`, `Send Messages`, `Send Messages in Threads`, `Attach Files`, `Read Message History`, `Add Reactions`, `Manage Messages`, `Connect`, `Speak`, and `Send Voice Messages`.
4. Copy the bot token.

### 2. Run with Nix (macOS / Linux / NixOS)

Install Nix with flakes enabled, configure your token, and start the bot:

```sh
mkdir -p ~/.config/discord-bot
cp deploy/oracle/.env.example ~/.config/discord-bot/capyslop.env
chmod 600 ~/.config/discord-bot/capyslop.env
# Edit ~/.config/discord-bot/capyslop.env and set DISCORD_TOKEN
./run.sh
```

Alternatively, `./run.sh` also reads a plain token from `~/.config/discord-bot/token` (mode `600`) or a `.env` file in the repository root.

### 3. Run Without Nix (Ubuntu / Debian / Oracle Cloud)

For standard Linux hosts (both ARM64 Ampere A1 and x86_64), use the idempotent bootstrap script and see [docs/oracle-deploy.md](docs/oracle-deploy.md):

```sh
# Full local stack (bot + Kokoro CPU TTS + SD-Turbo + Typst + native SIMD + systemd)
./deploy/oracle/install.sh --all

# Lightweight cloud-fallback profile (e.g. 1 GB RAM VMs using GEMINI_API_KEY)
./deploy/oracle/install.sh --with-native --with-systemd
```

Run the preflight checker before starting the bot to verify tokens, SQLite WAL/FTS5, Opus/FFmpeg, and optional workers:

```sh
python3 scripts/doctor.py
```

### 4. Optional AI, Voice, Image & Karaoke Backends

| Backend | Default / Local Option | Cloud Fallback | Guide |
| --- | --- | --- | --- |
| **LLM (`?ask`, gameshows)** | OpenAI-compatible server at `LLM_URL` (default `http://127.0.0.1:8080`, e.g. `llama-server`) | `LLM_FALLBACK_GEMINI=1` with `GEMINI_API_KEY` | [deploy/oracle/.env.example](deploy/oracle/.env.example) |
| **Voice / TTS** | Local CPU Kokoro ONNX worker (`speech/setup.sh`) | `VOICE_FALLBACK_GEMINI=1` with `GEMINI_API_KEY` | [docs/kokoro-worker.md](docs/kokoro-worker.md) |
| **Images (`?draw`)** | Local CPU SD-Turbo `sd-server` (`scripts/fetch-image-model.sh`) | `IMAGE_BACKEND=auto` or `gemini` with `GEMINI_API_KEY` | [docs/image-worker.md](docs/image-worker.md) |
| **Karaoke ML & Stage** | Built-in Python/FFmpeg DSP + 60 fps web stage (`KARAOKE_STAGE_PORT`, default `8765`) | Optional Demucs + CTC ML worker (`karaoke/worker.py`) | [docs/karaoke-worker.md](docs/karaoke-worker.md) |

## Configuration

Copy [deploy/oracle/.env.example](deploy/oracle/.env.example) to `.env` or `~/.config/discord-bot/capyslop.env` (`chmod 600`) for the complete annotated template. Key variables for fresh self-hosted deployments:

| Variable | Description |
| --- | --- |
| `DISCORD_TOKEN` | Bot token (or stored in `~/.config/discord-bot/token`). |
| `BOT_PREFIX` | Command prefix (default `?`). |
| `BOT_OWNER_NAME` | Owner handle shown in `?about`. |
| `ALLOWED_CHANNELS` | Set `none` or `*` to allow all channels in all servers, or `guild_id:chan1,chan2;...` to restrict. |
| `SUPER_GUILD_IDS` | Set `*` to enable `?super` in all servers, `none` to disable, or `=guild1,guild2` to replace defaults. |
| `PURGE_TESTER_USER_ID` | Set `0` on fresh deployments to limit `?purge` to bot messages only. |
| `DISCORD_BOT_DB` | SQLite database path (default `~/.local/share/discord-bot/bot.db`). |
| `CAPYSLOP_FAST` | Set `0` to disable native C/C++ SIMD libraries and use pure Python. |
| `CAPYSLOP_SPECULATE` | Set `0` to disable speculative prefetching. |

## Documentation

Browse the compiled interactive documentation site at **[yujieteo.github.io/discord-bot](https://yujieteo.github.io/discord-bot/)**, or read the source guides directly:

| Document | Contents |
| --- | --- |
| [docs/architecture.md](docs/architecture.md) | Six-layer acyclic architecture (`L0`–`L5`), process topology, CI gates, and structural decisions. |
| [docs/oracle-deploy.md](docs/oracle-deploy.md) | Non-Nix Ubuntu/Debian & Oracle Cloud ARM64/x86_64 deployment and systemd guide. |
| [docs/kokoro-worker.md](docs/kokoro-worker.md) | Isolated CPU Kokoro ONNX speech worker setup, protocol, and settings. |
| [docs/image-worker.md](docs/image-worker.md) | Local CPU SD-Turbo `sd-server` setup, model checksums, and Gemini fallback. |
| [docs/karaoke-worker.md](docs/karaoke-worker.md) | Optional Demucs/CTC karaoke ML worker and 60 fps lyric-stage web server. |
| [docs/state-machines.md](docs/state-machines.md) | Game, card, worker, and Sans-I/O guild voice arbiter state machines. |
| [docs/speculative-execution.md](docs/speculative-execution.md) | Priority-gated speculative prefetching (`FOREGROUND > SPECULATIVE`) and epoch fencing. |
| [docs/microarchitecture-perf.md](docs/microarchitecture-perf.md) | Native C11/C++20 SIMD kernels (`AVX2`/`NEON`), C-API extension, and differential oracles. |
| [docs/linguistic-readability.md](docs/linguistic-readability.md) | Automated command-help readability and capybara persona register checks. |

## Wordle Solver

`?wordle`, `?wordle_analyse`, and `?capywordle` use the native C++20 NEON/AVX2 exact minisum solver (`friendbot/_wordle_exact.cpp` -> `libcapywordle`, wrapped with a two-tier memory/disk cache in `friendbot/wordle_exact.py`) together with the packaged decision trees in `wordle/trees.zip` and `wordle/manifest.json`.

Last synced from [`yujieteo/wordle-solver`](https://github.com/yujieteo/wordle-solver) on `2026-12-16` (NYT dictionary snapshot `2026-06-03`): 4 dictionaries (`nyt-3209`, `nyt-2983`, `orig-2315`, `all-14855`) and 115 verified trees, including 29 proven-exact minisum trees (100% proven exact worst-case max and best average <= 6 across all 14,855 starters on all three curated dictionaries, including `nyt-3209` Hard max = 6 [`0/14,855` in 5] and `TARSE` 3.68713), exact max-6 Normal trees (`TARNS`, `LANTS`, `LARNT`) + proven Normal `Avg in [3.75160, 4.10104]` + proven Hard max `in [7, 9]` (verified max-9 `CLAMP`/`TRUMP`/`CHOMP`) + proven Hard `Avg in [3.80828, 4.44719]` on all 14,855 words, and 10 audited Bellman `P(<=4)` trees. All 23 exhaustive proof certificates and 134 SHA-256 checksums live in `yujieteo/wordle-solver` at `proofs/PROOF_SUMMARY.md`.

## Development & Contributing

Run the full parallel test suite:

```sh
nix develop --command python scripts/run_tests_parallel.py -j 4
```

Run a single test module or class:

```sh
nix develop --command python -m unittest tests.test_architecture
```

Run all static, architecture, docs, doctest, and linguistic gates enforced in CI (`.github/workflows/checks.yml`):

```sh
nix shell --inputs-from . nixpkgs#ruff nixpkgs#basedpyright --command bash -c '
  ruff check --no-cache &&
  ruff format --check --no-cache &&
  basedpyright
'
nix develop --command python scripts/check_architecture.py --check --report
nix develop --command python -m doctest friendbot/vc_arbiter.py
nix develop --command python scripts/build_docs.py --check
nix develop --command python scripts/bench_linguistics.py --check
```

Important contributor invariants:

- **Architecture & zero-slop rules** (`scripts/check_architecture.py`): imports must strictly obey the `L0`–`L5` DAG (no cycles, no cross-cog `L4 -> L4` imports); zero non-directive `#` comments in `friendbot/` (keep `# SAFETY:`, `# INVARIANT:`, `# noqa`, `# pyright:` directives only); zero `# type: ignore`; functions `<= 80` LOC; zero discarded `arbiter.apply()` effects; zero dynamic `getattr` voice/super hook probes; new modules `<= 700` LOC, `0` `Any`/`cast(Any)` refs, `0` `as X` re-export shims, nesting depth `<= 5`, `< 6` params, no positional bool traps, and `<= 15` `self.*` attrs per class. See [docs/architecture.md](docs/architecture.md).
- **Database safety**: `build_bot()` opens `~/.local/share/discord-bot/bot.db` unless `DISCORD_BOT_DB` is set. Always point `DISCORD_BOT_DB` to a scratch file in tests or scripts.
- **State machines**: If you change the steps of a game or voice flow, update [docs/state-machines.md](docs/state-machines.md) in the same change.
- **Native kernels**: Run `./scripts/build_fast.sh` (or `./scripts/build_fast.sh --pgo` for PGO+LTO) to rebuild `libcapyfast`, `_capyfast_ext`, and `libcapywordle` locally.

## Versions

`flake.lock` pins `nixpkgs`, Python, and system dependencies (`nix flake update` moves the pin). Tags named `vYYYY.MM.DD` mark historical snapshots of `main`.

The bot reports its runtime version as the short commit hash and date via `CAPYSLOP_VERSION` (set by `run.sh`) or `git log`, falling back to `unknown` if git is unavailable.

## License & Third-Party Notices

This repository is licensed under the [MIT License](LICENSE).

Optional external weights and bundled datasets carry their own upstream licences:

- **Kokoro ONNX / Kokoro-82M** (downloaded separately by `speech/setup.sh`): MIT (`kokoro-onnx`) and Apache-2.0 (`Kokoro-82M`).
- **stable-diffusion.cpp / SD-Turbo** (built/downloaded separately by `deploy/oracle/install.sh --with-sd` and `scripts/fetch-image-model.sh`): MIT (`stable-diffusion.cpp`) and Stability Community Licence (`SD-Turbo`).
- **Wordle decision trees** (`wordle/trees.zip`): MIT, synced from [`yujieteo/wordle-solver`](https://github.com/yujieteo/wordle-solver).
- **Cryptic crossword corpus** (`cryptic/clues.json.gz`): single-word Guardian & Everyman clues synced from [`yujieteo/minute-cryptic`](https://github.com/yujieteo/minute-cryptic).
