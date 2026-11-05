# Local image generation

`?draw <words>` posts one crayon-style picture card. The pictures are made on the desktop CPU by SD-Turbo (Stability Community Licence, free under 1 million USD yearly revenue, plus its acceptable use policy) in a warm `sd-server` process from stable-diffusion.cpp (MIT). The graphics card stays unused: `--backend cpu`.

## Setup

1. Download the two models once (about 5.2 GB, checksums pinned):

   ```sh
   ./scripts/fetch-image-model.sh
   ```

2. Run the bot as usual. The first picture starts the worker, which takes about 12 s. The worker then stays warm and holds about 4 GB of RAM.

Settings (environment): `IMAGE_MODELS` (model folder, default `~/.local/share/discord-bot/models`), `IMAGE_PORT` (default 18234), `IMAGE_COMMAND` (replaces the whole worker command).

## Measured on the desktop (Ryzen 7 5800X, 8 cores)

The plan estimated 5 to 15 s at 512x512. Measured, that was wrong:

- 512x512 with the model's own decoder: 152 s (the decoder alone took 116 s).
- 384x384 with the tiny TAESD decoder: 24 s.
- 256x256 with TAESD, 1 step, warm: about 11 s. The bot uses this.

## Rules

- Words: the friend's words as typed (cut at 200 characters) plus the fixed style `crayon drawing`, with a fixed negative prompt.
- Word filter: sexual, nudity and gore words get a fixed funny refusal and never reach the model. It matches whole words after lowercasing, simple leetspeak and spaced-out letters. It is a word list, not a content checker; the model has none.
- Queue: one picture runs at a time, at most 3 wait (a waiting request gets a ⏳ reaction), more get the busy line. When the worker is down, the down line replies.
- Where pictures come from: `?draw`, `?ask draw ...` (also `paint`, `sketch`, `doodle`), every applied `?givecapy` gift (a picture of the gift, no caption), and the dream capy shows to a `?givecapy` while asleep. The gift and dream pictures are silent when blocked, busy or down.
- Pictures are not stored. Discord keeps posted pictures under its normal message rules.
