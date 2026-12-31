# Capyslop Architecture

High-level structural invariants and runtime boundaries that are not obvious from reading a single module.

## 1. Six-Layer Acyclic Architecture (`L0`–`L5`)

Imports must flow strictly downward (`dst_layer <= src_layer`), with zero cycles and zero peer imports between feature cogs (`L4 -> L4` is forbidden). Enforced by `scripts/check_architecture.py`.

| Layer | Responsibility | Representative Modules |
| --- | --- | --- |
| **L0** | Foundations, config, pure text/math rules, speculation runtime, native SIMD bindings | `friendbot/config.py`, `friendbot/limits.py`, `friendbot/discord_md.py`, `friendbot/search_text.py`, `friendbot/search_math.py`, `friendbot/speculate.py`, `friendbot/fast.py`, `friendbot/fast_loader.py` |
| **L1** | SQLite WAL persistence & FTS5 search storage | `friendbot/storage.py`, `friendbot/storage_schema.py`, `friendbot/storage_database.py`, `friendbot/storage_clips.py`, `friendbot/search_store.py`, `friendbot/search_refs.py`, `friendbot/search_ref_seed.py` |
| **L2** | Domain engines, DSP/audio pipeline, external clients & worker bridges | `friendbot/ask_client.py`, `friendbot/gemini_api.py`, `friendbot/kokoro.py`, `friendbot/image_worker.py`, `friendbot/voice_mixer.py`, `friendbot/vc_arbiter.py`, `friendbot/music_models.py`, `friendbot/karaoke_runner.py`, `friendbot/math_engine.py`, `friendbot/parody.py`, `friendbot/search_sources.py`, `friendbot/wordle_exact.py` |
| **L3** | Discord UI views/modals/cards & shared cog orchestration helpers | `friendbot/ui.py`, `friendbot/menus.py`, `friendbot/channel_governor.py`, `friendbot/clips_payload.py`, `friendbot/tts_presets.py`, `friendbot/gameshow_views.py`, `friendbot/music_views.py`, `friendbot/karaoke_views.py`, `friendbot/search_views.py`, `friendbot/wordle_views.py` |
| **L4** | Isolated Discord feature cogs (no cross-cog imports) | `friendbot/about.py`, `friendbot/ask.py`, `friendbot/capy.py`, `friendbot/capywordle.py`, `friendbot/clips.py`, `friendbot/cryptic.py`, `friendbot/gameshow.py`, `friendbot/imagegen.py`, `friendbot/karaoke.py`, `friendbot/music.py`, `friendbot/priorities.py`, `friendbot/purge.py`, `friendbot/search.py`, `friendbot/tidy.py`, `friendbot/tts.py`, `friendbot/wordle.py`, `friendbot/wordle_analyse.py` |
| **L5** | Bot entrypoint, cog assembly, hub & slash command tree | `bot.py`, `friendbot/app.py`, `friendbot/hub.py`, `friendbot/help.py`, `friendbot/slash.py`, `friendbot/slash_media.py`, `friendbot/slash_games.py`, `friendbot/slash_tools.py` |

### Module Naming & New-File Rules

`layer_of()` in `scripts/check_architecture.py` resolves explicit `LAYER_MAP` entries first, then deterministic naming conventions:

- Suffix `*_views`, `*_ui`, `*_cards` → **L3**
- Prefixes: `fast_*` → **L0**; `storage_*` → **L1**; `voice_*`, `music_*`, `karaoke_*`, `search_*`, `math_*`, `parody_*`, `wordle_*`, `quip_*` → **L2**; `capy_*`, `clips_*`, `tts_*`, `gameshow_*` → **L3**; `slash_*` → **L5**
- New modules must stay `<= 700` LOC, `<= 80` LOC per function, `0` `Any`/`cast(Any)` references, and `0` ruff complexity findings (`C901`, `PLR0911`, `PLR0912`, `PLR0915`).

## 2. Runtime Process & Worker Topology

```text
Discord Gateway / REST / Voice
        │
        ▼
  bot.py -> friendbot/app.py (single asyncio event loop)
   ├── SQLite WAL: bot.db (friendbot/storage_database.py) & search.db (friendbot/search_store.py)
   ├── SpeculativeGovernor (friendbot/speculate.py) — FOREGROUND > SPECULATIVE gates
   ├── LLM: OpenAI-compatible llama-server (LLM_URL) or Gemini fallback (friendbot/ask_client.py)
   ├── Voice TTS: long-lived Kokoro CPU subprocess (speech/worker.py, docs/kokoro-worker.md)
   │              or Gemini Live/TTS fallback (friendbot/gemini_live.py)
   ├── Images: warm CPU sd-server subprocess (friendbot/image_worker.py, docs/image-worker.md)
   │           or Gemini image backend
   ├── Karaoke Stage: in-process aiohttp 60 fps WebSocket/SSE server (friendbot/karaoke_stage.py)
   │                  + optional Demucs/CTC worker (karaoke/worker.py, docs/karaoke-worker.md)
   └── Math Render: ephemeral rlimit-sandboxed typst / xelatex / pdftoppm (friendbot/math_toolchain.py)
```

Per-guild voice ownership (`Disconnected`, `IdleInVC`, `MusicOwned`, `KaraokeOwned`, `GameShowOwned`) is governed by the Sans-I/O arbiter in `friendbot/vc_arbiter.py` (see `docs/state-machines.md` and `docs/speculative-execution.md`).

## 3. Automated CI Gates

Enforced in `.github/workflows/checks.yml` and `pyproject.toml`:

- **Lint & Format**: `ruff check --no-cache` (`E`, `F`, `W`, `I`, `UP`, `B`, `SIM`, `RUF`, `ERA001`, `BLE001`, `PGH003`, `RUF100`) and `ruff format --check --no-cache`.
- **Static Typing**: `basedpyright` (`typeCheckingMode = "standard"`, `failOnWarnings = true`, `reportImportCycles = "error"`).
- **Architecture & Zero-Slop Gate**: `scripts/check_architecture.py --check` enforces seven hard zero-tolerance invariants (**0** unreachable modules, **0** import cycles, **0** unmapped modules, **0** DAG violations, **0** non-directive `#` comments, **0** `# type: ignore`, **0** functions `> 80` LOC) plus downward-only ratchets in `.arch-baseline.json`.
- **Linguistic Gate**: `scripts/bench_linguistics.py --check` verifies command help/UI readability and capybara persona cadence (`docs/linguistic-readability.md`).
- **Tests & Preflight**: `scripts/run_tests_parallel.py -j 4` (including `tests/test_architecture.py`) and host deployment preflight via `scripts/doctor.py`.

## 4. Irreducible Architectural Decisions

- **Retired SQLite tables remain in schema**: `friendbot/storage_schema.py` intentionally keeps `CREATE TABLE IF NOT EXISTS` definitions for retired features (`adventure_saves`, `aura_titles`, `awards`, `quip_wins`, `samsara_guilds`, `samsara_scores`, `verdicts`) so existing production `bot.db` files stay readable and upgrade safely without data loss (see `docs/economy-retirement.md`).
- **Native SIMD kernels with pure-Python parity**: hot DSP, limiter, karaoke, and Wordle paths run through C11 (`friendbot/_fast.c`, `friendbot/_capyfast_ext.c` via `friendbot/fast_loader.py`) and C++20 (`friendbot/_wordle_exact.cpp` via `friendbot/wordle_exact.py`), compiled for `x86_64` (AVX2/FMA3/BMI2) and `aarch64` (NEON/CRC32) via `scripts/build_fast.sh` or `flake.nix`. Setting `CAPYSLOP_FAST=0` falls back cleanly to pure Python, verified by differential oracles in `tests/test_fast_kernels.py` (`docs/microarchitecture-perf.md`).
- **Nix-optional Oracle Cloud ARM64 & x86_64 portability**: development and NixOS desktop hosts use `flake.nix`, while standard Ubuntu/Debian OCI hosts deploy cleanly without Nix using `.venv`, `deploy/oracle/install.sh`, `deploy/oracle/capyslop.service`, and `run.sh` — scaling from full local CPU workers on Ampere A1 down to Gemini cloud fallbacks on E2.1.Micro (`docs/oracle-deploy.md`).
