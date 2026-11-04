# Native Kokoro answers

Capyslop keeps each final `?ask` text card, then posts one completed native
Discord voice message in the same permitted chat. Replies to capyslop's text
answers enter the same `?ask` path. Voice-only messages have no transcript to
continue; reply to the text card instead. Fixed model-down, empty-question and
sleeping replies also get speech, without additional model calls. The sleeping
reply finishes its existing edits before speech starts. Gifts, games, duels,
court and unsolicited chat remain text-only.

Speech uses the checked, case-normalized and length-limited final reply.
Asterisks disappear but roleplay words remain. Speech omits code and URLs,
keeps link labels, removes formatting, and resolves cached member, role and
channel mentions to names. Unknown mentions become “someone”. The text card
is unchanged and remains the transcript. Empty sanitized text produces no clip.

## Runtime

The bot starts one persistent subprocess on its first speech request, waits
for readiness, continuously drains stdout and matches JSON-lines responses by
id. It reuses that worker until shutdown. See [the shared worker
protocol](kokoro-worker.md) for setup and assets. Synthesis runs on CPU outside
the bot event loop. The bot admits one active speech job plus at most three
waiting, without holding the model lock or delaying other commands. The
worker has the same bound. Speech notices never replace the text answer.

The default launcher is `nix develop <project>#speech -c <project>/speech/run.sh`.
Install the shared assets once with `nix develop .#speech -c ./speech/setup.sh`.
The default bot development shell declares FFmpeg with libopus. The service
must declare its own launcher, Nix/runtime access, asset access and FFmpeg in
dotfiles `machines/desktop.nix`; this change does not edit dotfiles, restart the
bot or deploy a service.

Optional environment settings:

| Setting | Default | Meaning |
| --- | --- | --- |
| `KOKORO_COMMAND` | Nix launcher above | Shell-style argument list, executed without a shell; use an absolute service launcher when appropriate. |
| `KOKORO_VOICE` | `af_heart` | One installed English voice. |
| `KOKORO_SPEED` | `1` | Worker speed; supported range 0.5–2. |
| `KOKORO_FFMPEG` | `ffmpeg` | Encoder executable, preferably an absolute service path. |
| `KOKORO_ASSETS` | `~/.local/share/kokoro` | Shared model, voices and runtime; inherited by the worker launcher. |

Worker readiness and each request have a 120-second timeout. Encoding has a
30-second timeout. Shutdown cancels queued work, closes stdin, waits for the
worker to drain, then terminates it if necessary. Failed synthesis is not
replayed; a later answer can start a fresh worker after an exited process.

## Native upload and cleanup

The encoder reads mono PCM16 WAV bytes from memory and writes mono 48 kHz,
32 kbps Opus/Ogg through pipes. It computes actual duration from the WAV
frames and a maximum 256-byte RMS waveform normalized to its peak. No runtime
clip file is created. The upload stream closes on success, error or
cancellation; completed tasks release the audio buffers.

A small adapter calls the existing discord.py authenticated HTTP connection,
including its rate-limit handling. It sends one `audio/ogg` part named
`files[0]`, matching attachment id 0, actual `duration_secs`, base64 waveform
and `IS_VOICE_MESSAGE` (8192). It sends no accompanying content. A stable nonce
based on the text message id and `enforce_nonce` protect transport retries;
the speech queue also rejects duplicate text message ids in its recent
history. An uncertain upload is never explicitly replayed by the speech code.

Before synthesis and upload, the bot checks the existing channel restriction
and View Channel, Attach Files, Send Voice Messages, and Send Messages (or
Send Messages in Threads). It changes no permissions. Missing permissions,
a full queue, worker errors and upload errors leave the text intact and give
a short notice when possible. Discord-hosted clips persist under normal
message rules; local cleanup does not delete them.

Logs separate model queue, model generation, checking (including any
regeneration), speech queue, worker queue, synthesis, WAV preparation, Opus
encoding and upload. They do not log audio or reply contents. Worker timing
alone does not establish total posting delay or a near-real-time guarantee.

## Tests and live verification

`nix develop -c ./scripts/check.sh` covers final-reply hooks, fallback and
sleep paths, continuation routing, sanitation, admission, permissions,
failures, shutdown, the JSON-lines protocol, actual FFmpeg encoding and the
native multipart payload through a local HTTP receiver. The PCM fixture
`tests/fixtures/kokoro-warm-water.wav` is a genuine CPU Kokoro `af_heart`,
speed 1 utterance of “warm water.” created as deterministic test input.
Tests do not download a model or use a Discord sign-in.

A live post needs separate consent. Check the returned native flag and
attachment metadata, then inspect Discord's waveform and play the clip.
Do not infer audibility from a successful upload or codec inspection. The
worker's desktop measurements are in the shared worker document; complete
Discord timing and presentation require the live integration check.
