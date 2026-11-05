# Native Kokoro answers

Capyslop keeps each final `?ask` text card, then posts one completed native
Discord voice message in the same permitted chat. Replies to capyslop's text
answers enter the same `?ask` path. Voice-only messages have no transcript to
continue; reply to the text card instead. Fixed model-down, empty-question and
sleeping replies also get speech, without additional model calls. The sleeping
reply finishes its existing edits before speech starts. Gifts, games, court
and unsolicited chat remain text-only.

Speech uses the checked, case-normalized and length-limited final reply.
Single-asterisk action spans use the narrator; the remaining text uses the
capybara. The bot removes code and URLs before finding actions, so code and
bold formatting do not become narrator speech. It keeps link labels, removes
formatting, and resolves cached member, role and channel mentions to names.
Unknown mentions become “someone”. Empty parts disappear, adjacent parts of
the same role combine, and all remaining parts stay in their original order.
The text card is unchanged and remains the transcript. Empty sanitized speech
produces no clip.

The captain selected Fenrir (`am_fenrir`) raised by 12 semitones for capybara
speech and normal Heart (`af_heart`) for narrator actions. Both synthesize at
speed 1. Each contiguous part needs one worker call: action, speech, action
uses three calls rather than one. The bot joins their PCM audio into one WAV
and uploads one native voice message, never separate clips per character.

## Runtime

The bot starts one persistent subprocess on its first speech request, waits
for readiness, continuously drains stdout and matches JSON-lines responses by
id. It reuses that worker until shutdown. See [the shared worker
protocol](kokoro-worker.md) for setup and assets. Synthesis runs on CPU outside
the bot event loop. The bot admits one active speech job plus at most three
waiting, without holding the model lock or delaying other commands. A whole
reply occupies one queue slot across every role, pitch processing and upload;
parts do not consume extra admission slots. The worker has the same bound.
Speech notices never replace the text answer.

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
| `KOKORO_VOICE` | `am_fenrir` | Installed English capybara voice. |
| `KOKORO_NARRATOR_VOICE` | `af_heart` | Contrasting narrator voice, at normal pitch. |
| `KOKORO_PITCH_SEMITONES` | `12` | Post-synthesis capybara pitch shift, 0–24 semitones. |
| `KOKORO_SPEED` | `1` | Shared synthesis speed; pitch shifting does not change it. |
| `KOKORO_FFMPEG` | `ffmpeg` | Encoder executable, preferably an absolute service path. |
| `KOKORO_ASSETS` | `~/.local/share/kokoro` | Shared model, voices and runtime; inherited by the worker launcher. |

Worker readiness and each request have a 120-second timeout. Encoding has a
30-second timeout. Shutdown cancels queued work, closes stdin, waits for the
worker to drain, then terminates it if necessary. Failed synthesis is not
replayed; a later answer can start a fresh worker after an exited process.

## Native upload and cleanup

The encoder reads mono PCM16 WAV bytes from memory. Capybara parts receive a
pitch shift with inverse tempo compensation; narrator parts receive none.
The declared FFmpeg build lacks the optional dedicated pitch filter, so the
pipeline changes the sample clock, resamples, then compensates with `atempo`.
It restores and checks the exact original sample rate and frame count rather
than merely playing the speech faster. Temporary processing rate is not the
final playback speed.

The bot concatenates the PCM parts in order and writes one mono 48 kHz,
32 kbps Opus/Ogg stream through pipes. It computes actual duration and a
maximum 256-byte RMS waveform from the final joined audio. If any later part,
pitch conversion or encoding fails, it uploads no partial clip. No runtime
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
regeneration), speech queue, worker queue, each role's synthesis, WAV
preparation, capybara pitch processing, joining, Opus encoding and upload.
They do not log audio or reply contents. Worker timing
alone does not establish total posting delay or a near-real-time guarantee.

## Tests and live verification

`nix develop -c ./scripts/check.sh` covers final-reply hooks, fallback and
sleep paths, continuation routing, ordered action/speech parts, sanitation,
admission, permissions, partial-part failure, shutdown, the JSON-lines
protocol, actual FFmpeg pitch/encoding and the native multipart payload
through a local HTTP receiver. The genuine speech fixture also checks that
an octave shift raises fundamental pitch while preserving duration and the
word-energy timing. The PCM fixture
`tests/fixtures/kokoro-warm-water.wav` is a genuine CPU Kokoro `af_heart`,
speed 1 utterance of “warm water.” created as deterministic test input.
Tests do not download a model or use a Discord sign-in.

A live post needs separate consent. Check the returned native flag and
attachment metadata, then inspect Discord's waveform and play the clip.
Do not infer audibility from a successful upload or codec inspection. The
worker's desktop measurements are in the shared worker document; complete
Discord timing and presentation require the live integration check.

## Measured desktop ask (5 November 2026, Singapore time)

A controlled live test used the actual ask handler, local model, text checker,
shared worker and Discord upload. It posted a bot-authored question requesting
this exact answer:

> *stares at the orange.* the orange has hired a lawyer. *looks away.*

The final native clip was 3.96 seconds long. From starting the question send
to receiving Discord's voice-message response took 7.285 seconds; Discord's
message creation timestamps differed by 6.772 seconds. This included a fresh
worker process rather than an already-warm process. Every number below was
measured; no estimated warm-worker result is substituted.

| Stage | Seconds |
| --- | --- |
| Question send | 0.364 |
| Model answer | 2.420 |
| Text checking | 0.003 |
| Text answer send | 0.404 |
| Worker launch and readiness | 1.784 |
| First Heart action | 0.548 |
| Fenrir speech | 0.593 |
| Capybara pitch processing | 0.024 |
| Second Heart action | 0.438 |
| Join | less than 0.001 |
| Final encoding | 0.064 |
| Native upload | 0.638 |

The input was a controlled bot-authored test, invoked locally through the real
ask handler without changing the running service. Human-message gateway
dispatch and Discord client display delay were not measured. Queue waits were
below one millisecond. This single example is a baseline for deployment
observation, not a response-time guarantee.

An earlier short comparison measured three synthesis calls at 1.558 seconds,
versus 1.223 seconds for one unsegmented call. Pitch processing added 0.022
seconds and final encoding took 0.064 seconds. The role voices differ, so this
is the cost of that actual pairing rather than a controlled universal overhead.
The chipmunk segment kept its sample rate and frame count, with measured median
fundamental pitch rising from about 135 Hz to 267 Hz.
