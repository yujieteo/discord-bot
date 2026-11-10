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

2. Run the bot as usual.
   The first picture starts the worker. This takes about 12 s.
   The worker then stays warm and holds about 4 GB of RAM.

Set these through the environment:

- `IMAGE_MODELS`: model folder. The default is `~/.local/share/discord-bot/models`.
- `IMAGE_PORT`: port. The default is 18234.
- `IMAGE_COMMAND`: replaces the whole worker command.

## Desktop times

These runs used a Ryzen 7 5800X with 8 cores.
The plan said 512x512 would take 5 to 15 s. The test showed that was wrong:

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
