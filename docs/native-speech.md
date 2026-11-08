# Native Kokoro answers

Capyslop keeps each final `?ask` text card.
It then posts one complete native Discord voice message in the same chat, if allowed.
Replies to capyslop's text answers use the same `?ask` path.
A voice-only post has no text from which to carry on the chat. Reply to the text card instead.
Fixed model-down, empty-question and sleep replies also get speech, with no extra model calls.
The sleep reply finishes its edits before speech starts.
Gifts, games, court and chat that was not asked for stay text-only.

Speech uses the final reply after text checks, case changes and length limits.
Actions wrapped in single asterisks use the narrator. The rest uses the capybara.
The bot removes code and URLs before it finds actions.
Code and bold text do not become narrator speech.
It keeps link labels and removes markup.
It turns cached member, role and channel mentions into names. Unknown mentions become “someone”.
Empty parts drop out. Parts next to each other with the same role join.
All parts that remain keep their order.
The text card stays unchanged as the record of what was said.
If no text is left after cleanup, there is no clip.

Capy is old, tired and cranky. It uses a deep, slow, weary old man's voice.
Its voice is Onyx (`am_onyx`), the deepest male voice in the installed pack.
Its pitch drops by 2 semitones and its speech speed is 0.8.
Narrator actions use normal Heart (`af_heart`) at speed 1.
The old capy voice was Fenrir (`am_fenrir`), raised by 12 semitones at speed 1.
Each part needs one worker call. Action, speech, action needs three calls, not one.
The bot joins their PCM audio into one WAV and uploads one native voice message.
It never sends a separate clip for each character.

## Runtime

The first speech request starts one long-lived subprocess.
The bot waits for it to be ready, drains stdout at all times and matches JSON-lines replies by id.
It reuses that worker until shutdown.
See [the shared worker format](kokoro-worker.md) for setup and files.
Speech runs on CPU outside the bot event loop.
The bot takes one active speech job plus at most three in the queue.
It does not hold the model lock or delay other commands.
A whole reply uses one queue slot through all roles, pitch work and upload.
Parts do not use more slots. The worker has the same bound.
Speech notices never replace the text answer.

The default launcher is `nix develop <project>#speech -c <project>/speech/run.sh`.
Install the shared files once with `nix develop .#speech -c ./speech/setup.sh`.
The default bot dev shell has FFmpeg with libopus.
The service must declare its own launcher, Nix/runtime access, shared file access and FFmpeg.
Put these in dotfiles `machines/desktop.nix`.
This change does not edit dotfiles, restart the bot or deploy a service.

You can set these through the environment:

| Setting | Default | Meaning |
| --- | --- | --- |
| `KOKORO_COMMAND` | Nix launcher above | Shell-style arg list, run without a shell. Use an absolute service launcher where needed. |
| `KOKORO_VOICE` | `am_onyx` | Installed English voice for capy. |
| `KOKORO_NARRATOR_VOICE` | `af_heart` | A distinct narrator voice, at normal pitch. |
| `KOKORO_PITCH_SEMITONES` | `-2` | Shift capy's pitch after speech is made. Range: −12 to 24 semitones. |
| `KOKORO_SPEED` | `0.8` | Capy's speech speed. The pitch shift does not change it. |
| `KOKORO_NARRATOR_SPEED` | `1` | Narrator speech speed. |
| `KOKORO_FFMPEG` | `ffmpeg` | Encoder to run. An absolute service path is best. |
| `KOKORO_ASSETS` | `~/.local/share/kokoro` | Shared model, voices and runtime. The worker launcher inherits this. |

The worker has 120 seconds to become ready. Each request has the same timeout.
Encoding has a 30-second timeout.
Shutdown cancels queued work, closes stdin and waits for the worker to finish its jobs.
It then stops the worker if needed.
The bot does not retry failed speech.
After a process exits, a later answer can start a fresh worker.

## Native upload and cleanup

The encoder reads mono PCM16 WAV bytes from memory.
Capy parts get a pitch shift with an inverse tempo change. Narrator parts do not.
The declared FFmpeg build lacks the optional pitch filter.
So this code changes the sample clock, resamples, then offsets the tempo with `atempo`.
It restores and checks the exact original sample rate and frame count.
It does not just speed up the speech. The interim sample rate is not the final playback speed.
A lower pitch uses the same steps, with `atempo` above 1.

The bot joins the PCM parts in order.
It writes one mono 48 kHz, 32 kbps Opus/Ogg stream through pipes.
It computes the real clip length and an RMS waveform of at most 256 bytes from the joined audio.
If a later part, pitch step or encoding fails, it uploads no partial clip.
The bot creates no clip file at run time.
The upload stream closes on success, error or cancel. Done tasks free the audio buffers.

A small adapter uses the existing signed-in discord.py HTTP link and its rate-limit handling.
It sends one `audio/ogg` part named `files[0]`.
This matches attachment id 0, real `duration_secs`, a base64 waveform and `IS_VOICE_MESSAGE` (8192).
It sends no text with it.
A stable nonce based on the text message id and `enforce_nonce` guard transport retries.
The speech queue also rejects text message ids from its recent history.
Speech code never starts a new retry when the upload result is unclear.

Before speech and upload, the bot checks the existing channel limit.
It checks View Channel, Attach Files and Send Voice Messages.
It checks Send Messages, or Send Messages in Threads for a thread.
It changes no access rights.
Missing rights, a full queue, worker errors and upload errors leave the text intact.
They add a short notice when possible.
Discord keeps posted clips under its normal message rules. Local cleanup does not delete them.

Logs split model queue time, text generation and checking, including a retry for new text.
They also split speech and worker queues, each role's speech and WAV prep.
They split capy's pitch work, joining, Opus encoding and upload too.
Logs contain no audio or reply text.
Worker timing alone does not prove total posting delay or promise near-real-time replies.

## Tests and live checks

`nix develop -c ./scripts/check.sh` tests final-reply hooks, fallback and sleep paths.
It checks reply routing, action and speech order, text cleanup, queue slots and access rights.
It also tests failure in a later part, shutdown, JSON-lines and real FFmpeg pitch/encoding.
A local HTTP receiver checks the native multipart payload.
The real speech fixture checks that an octave shift raises fundamental pitch.
It also checks that clip length and word-energy timing stay the same.
The PCM fixture `tests/fixtures/kokoro-warm-water.wav` is real CPU Kokoro speech.
It says “warm water” in `af_heart` at speed 1, made as fixed test input.
Tests do not fetch a model or use a Discord sign-in.

A live post needs separate consent.
Check its returned native flag and attachment data.
Then view Discord's waveform and play the clip.
An upload or codec check does not prove that it can be heard.
The shared worker guide has its desktop timings.
Full Discord timing and display checks need a live test of the joined system.

## Desktop ask test on 5 November 2026

The test date uses Singapore time.
A controlled live test used the real ask handler, local model, text checker, shared worker and Discord upload.
It posted a bot-authored question that asked for this exact answer:

> *stares at the orange.* the orange has hired a lawyer.
> *looks away.*

The final native clip was 3.96 seconds long.
From the question send to Discord's voice-message response took 7.285 seconds.
Discord's message creation timestamps were 6.772 seconds apart.
This used a fresh worker process, not one that was warm.
Every number below was measured. No estimated warm-worker time takes its place.

| Stage | Seconds |
| --- | --- |
| Question send | 0.364 |
| Model answer | 2.420 |
| Text checking | 0.003 |
| Text answer send | 0.404 |
| Worker launch and readiness | 1.784 |
| First Heart action | 0.548 |
| Fenrir speech | 0.593 |
| Capy's pitch work | 0.024 |
| Second Heart action | 0.438 |
| Join | less than 0.001 |
| Final encoding | 0.064 |
| Native upload | 0.638 |

The input was a controlled test written by the bot and run locally through the real ask handler.
It did not change the running service.
It did not time the gateway dispatch of a human message or Discord's client display delay.
Queue waits were below one millisecond.
This one example is a starting point for checks after deploy, not a response-time promise.

An earlier short test timed three speech calls at 1.558 seconds.
One call with no split took 1.223 seconds.
Pitch work added 0.022 seconds. Final encoding took 0.064 seconds.
The role voices differ. This shows the cost of that pair, not a controlled cost for all voices.
The chipmunk part kept its sample rate and frame count.
Its measured median fundamental pitch rose from about 135 Hz to 267 Hz.
