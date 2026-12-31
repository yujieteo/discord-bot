# Make images locally

`?draw <words>` posts one crayon-style picture card.
SD-Turbo draws on the desktop CPU. It runs in a warm `sd-server` process from stable-diffusion.cpp (MIT).
SD-Turbo uses the Stability Community Licence and its acceptable use policy.
The licence is free below 1 million USD in yearly revenue.
The graphics card stays unused: `--backend cpu`.

## Setup

1. Fetch the two models once. They take about 5.2 GB. Their checksums are pinned.

   ```sh
   ./scripts/fetch-image-model.sh
   ```

   On non-Nix Linux (such as OCI ARM64 Ampere A1), build `sd-server` with `./deploy/oracle/install.sh --with-sd` (installs `~/.local/bin/sd-server`).
   On low-RAM hosts (such as OCI E2.1.Micro), skip local SD and set `IMAGE_BACKEND=gemini` with `GEMINI_API_KEY`.

2. Run the bot as usual.
   The first picture starts the worker. This takes about 12 s on desktop (or ~15–30 s on 4-OCPU Ampere A1).
   The worker then stays warm and holds about 4–5 GB of RAM.

Set these through the environment:

- `IMAGE_BACKEND`: `auto` (default — local `sd-server` when installed, else Gemini if `GEMINI_API_KEY` is set), `local`, `gemini`, or `off`.
- `IMAGE_MODELS`: model folder. The default is `~/.local/share/discord-bot/models`.
- `IMAGE_URL`: point at an already-running `sd-server` (skips local subprocess spawn).
- `IMAGE_PORT`: local `sd-server` port. The default is `18234`.
- `IMAGE_SERVER_BIN`: explicit path to `sd-server` (auto-detected on `PATH`, `~/.local/bin/sd-server`, or `nix shell`).
- `IMAGE_THREADS`: optional `--threads N` flag passed to `sd-server`.
- `IMAGE_SIZE` / `IMAGE_STEPS`: default `256` / `1` (`IMAGE_SUPER_SIZE` / `IMAGE_SUPER_STEPS`: `384` / `2`).
- `IMAGE_COMMAND`: replaces the whole worker command.
- `GEMINI_IMAGE_MODEL`: Gemini model used when routing `?draw` via Gemini (defaults to `models/gemini-2.5-flash-image` in `gemini`/`auto` fallback mode).

## Desktop times

These runs used a Ryzen 7 5800X with 8 cores:

- 512x512 with the model's own decoder: 152 s. The decoder alone took 116 s.
- 384x384 with the tiny TAESD decoder: 24 s.
- 256x256 with TAESD, 1 step, warm: about 11 s. The bot uses this.

## Rules

- Prompt: the friend's words as typed, cut at 200 characters.
  The bot adds the drawing style of the capybara that draws, and a fixed negative prompt.
  Gift and dream pictures have no artist and use the style `crayon drawing`.
- Word filter: sexual, nudity and gore words get a fixed funny refusal. They never reach the model.
  The filter changes case, simple leetspeak and spaced-out letters, then matches whole words.
  It is a word list, not a content checker. The model has no content checker.
- Queue: one picture runs at a time. At most 3 wait, with a ⏳ reaction.
  More requests get the busy line. If the worker is down, the bot gives the down line.
- Sources: `?draw` and `?ask draw ...` also accept `paint`, `sketch` and `doodle`.
  Each applied `?givecapy` gift gets a picture with no caption.
  A `?givecapy` while capy sleeps can show a dream picture.
  Gift and dream pictures stay silent when blocked, busy or down.
- The bot does not store pictures.
  Discord keeps posted pictures under its normal message rules.
