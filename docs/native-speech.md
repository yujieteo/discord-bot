# Native Kokoro answers

Capyslop keeps each final `?ask` text card, then posts one completed native Discord voice message in the same permitted chat.
Replies to capyslop's text answers enter the same `?ask` path.
Voice-only messages have no transcript to continue.
Reply to the text card instead.
Fixed model-down, empty-question and sleeping replies also get speech, without more model calls.
The sleeping reply finishes its existing edits before speech starts.
Gifts, games, court and unsolicited chat remain text-only.

Speech uses the checked, case-normalized and length-limited final reply.
Single-asterisk action spans use the narrator.
The remaining text uses the capybara.
The bot removes code and URLs before it finds actions.
Code and bold formatting do not become narrator speech.
It keeps link labels, removes formatting, and resolves cached member, role and channel mentions to names.
Unknown mentions become “someone”.
Empty parts disappear, adjacent parts of the same role combine, and all remaining parts stay in their original order.
The text card stays unchanged and remains the transcript.
Empty sanitized speech produces no clip.

Capy is an old, tired and cranky capybara, so its speech uses a deep, slow and weary old man's voice.
Capybara speech uses Onyx (`am_onyx`), the deepest installed male voice, lowered by 2 semitones and synthesized at speed 0.8.
Narrator actions use normal Heart (`af_heart`) at speed 1.
The earlier capybara voice was Fenrir (`am_fenrir`) raised by 12 semitones at speed 1.
Each contiguous part needs one worker call: action, speech, action uses three calls rather than one.
The bot joins their PCM audio into one WAV and uploads one native voice message, never separate clips per character.

## Runtime

The bot starts one persistent subprocess on its first speech request, waits for readiness, continuously drains stdout and matches JSON-lines responses by id.
It reuses that worker until shutdown.
See [the shared worker protocol](kokoro-worker.md) for setup and assets.
Synthesis runs on CPU outside the bot event loop.
The bot admits one active speech job plus at most three in the queue.
It does not hold the model lock or delay other commands.
A whole reply occupies one queue slot across every role, pitch processing and upload.
Parts do not consume extra admission slots.
The worker has the same bound.
Speech notices never replace the text answer.

The default launcher is `nix develop <project>#speech -c <project>/speech/run.sh`.
Install the shared assets once with `nix develop .#speech -c ./speech/setup.sh`.
The default bot development shell declares FFmpeg with libopus.
The service must declare its own launcher, Nix/runtime access, asset access and FFmpeg in dotfiles `machines/desktop.nix`.
This change does not edit dotfiles, restart the bot or deploy a service.

Optional environment settings:

| Setting | Default | Meaning |
| --- | --- | --- |
| `KOKORO_COMMAND` | Nix launcher above | Shell-style argument list, executed without a shell. Use an absolute service launcher when appropriate. |
| `KOKORO_VOICE` | `am_onyx` | Installed English capybara voice. |
| `KOKORO_NARRATOR_VOICE` | `af_heart` | Contrasting narrator voice, at normal pitch. |
| `KOKORO_PITCH_SEMITONES` | `-2` | Post-synthesis capybara pitch shift, −12 to 24 semitones. |
| `KOKORO_SPEED` | `0.8` | Capybara synthesis speed. Pitch shifting does not change it. |
| `KOKORO_NARRATOR_SPEED` | `1` | Narrator synthesis speed. |
| `KOKORO_FFMPEG` | `ffmpeg` | Encoder executable, preferably an absolute service path. |
| `KOKORO_ASSETS` | `~/.local/share/kokoro` | Shared model, voices and runtime. Inherited by the worker launcher. |

Worker readiness and each request have a 120-second timeout.
Encoding has a 30-second timeout.
Shutdown cancels queued work, closes stdin, waits for the worker to drain, then stops it if necessary.
The bot does not replay failed synthesis.
A later answer can start a fresh worker after an exited process.

## Native upload and cleanup

The encoder reads mono PCM16 WAV bytes from memory.
Capybara parts receive a pitch shift with inverse tempo compensation.
Narrator parts receive none.
The declared FFmpeg build lacks the optional dedicated pitch filter, so the pipeline changes the sample clock, resamples, then compensates with `atempo`.
It restores and checks the exact original sample rate and frame count rather than merely speed up the speech.
Temporary processing rate is not the final playback speed.
A downward shift uses the same steps with `atempo` above 1.

The bot concatenates the PCM parts in order and writes one mono 48 kHz, 32 kbps Opus/Ogg stream through pipes.
It computes actual duration and a maximum 256-byte RMS waveform from the final joined audio.
If any later part, pitch conversion or encoding fails, it uploads no partial clip.
The bot creates no runtime clip file.
The upload stream closes on success, error or cancellation.
Completed tasks release the audio buffers.

A small adapter calls the existing discord.py authenticated HTTP connection, including its rate-limit handling.
It sends one `audio/ogg` part named `files[0]`, matching attachment id 0, actual `duration_secs`, base64 waveform and `IS_VOICE_MESSAGE` (8192).
It sends no accompanying content.
A stable nonce based on the text message id and `enforce_nonce` protect transport retries.
The speech queue also rejects duplicate text message ids in its recent history.
An uncertain upload is never explicitly replayed by the speech code.

Before synthesis and upload, the bot checks the existing channel restriction.
It also checks View Channel, Attach Files and Send Voice Messages.
It checks Send Messages, or Send Messages in Threads for a thread.
It changes no permissions.
Missing permissions, a full queue, worker errors and upload errors leave the text intact and give a short notice when possible.
Discord-hosted clips persist under normal message rules.
Local cleanup does not delete them.

Logs separate model queue, model generation and checking, including regeneration.
They also separate speech and worker queues, each role's synthesis, WAV preparation, capybara pitch processing, joining, Opus encoding and upload.
They do not log audio or reply contents.
Worker timing alone does not establish total posting delay or a near-real-time guarantee.

## Tests and live verification

`nix develop -c ./scripts/check.sh` covers final-reply hooks, fallback and sleep paths.
It checks continuation routing, ordered action/speech parts, sanitation, admission and permissions.
It also checks partial-part failure, shutdown, the JSON-lines protocol and actual FFmpeg pitch/encoding.
A local HTTP receiver checks the native multipart payload.
The genuine speech fixture also checks that an octave shift raises fundamental pitch and keeps the duration and the word-energy timing.
The PCM fixture `tests/fixtures/kokoro-warm-water.wav` is a genuine CPU Kokoro `af_heart`, speed 1 utterance of “warm water,” created as deterministic test input.
Tests do not download a model or use a Discord sign-in.

A live post needs separate consent.
Check the returned native flag and attachment metadata, then inspect Discord's waveform and play the clip.
Do not infer audibility from a successful upload or codec inspection.
The worker's desktop measurements are in the shared worker document.
Complete Discord timing and presentation require the live integration check.

## Measured desktop ask (5 November 2026, Singapore time)

A controlled live test used the actual ask handler, local model, text checker, shared worker and Discord upload.
It posted a bot-authored question requesting this exact answer:

> *stares at the orange.* the orange has hired a lawyer.
> *looks away.*

The final native clip was 3.96 seconds long.
The time from the question send to Discord's voice-message response was 7.285 seconds.
Discord's message creation timestamps differed by 6.772 seconds.
This included a fresh worker process rather than an already-warm process.
The test measured every number below.
It substitutes no estimated warm-worker result.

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

The input was a controlled bot-authored test, invoked locally through the real ask handler.
It did not change the running service.
The test did not measure human-message gateway dispatch or Discord client display delay.
Queue waits were below one millisecond.
This single example is a baseline for deployment observation, not a response-time guarantee.

An earlier short comparison measured three synthesis calls at 1.558 seconds, versus 1.223 seconds for one unsegmented call.
Pitch processing added 0.022 seconds and final encoding took 0.064 seconds.
The role voices differ, so this is the cost of that actual pairing rather than a controlled universal overhead.
The chipmunk segment kept its sample rate and frame count, with measured median fundamental pitch rising from about 135 Hz to 267 Hz.
