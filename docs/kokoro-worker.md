# Shared desktop CPU speech worker

This is the shared speech worker for the bot's voice replies.
Setup changes no model settings, login data, services, dotfiles or vid files.

## Install once and share the files

Run this from the project on the desktop (NixOS):

```sh
nix develop .#speech -c ./speech/setup.sh
nix develop .#speech -c ./speech/run.sh
```

Or on standard Linux (including Ubuntu/Debian OCI ARM64 & x86_64) without Nix:

```sh
./speech/setup.sh
./speech/run.sh
```

`speech/setup.sh` uses `python3.12` if present on `PATH`, or lets `uv` auto-provision Python 3.12 automatically. All pinned wheels in `speech/uv.lock` include both `aarch64` and `x86_64` Linux builds.

The separate speech shell has Python 3.12, uv, curl and coreutils.
It also has the C++ runtime that ONNX wheels need on NixOS.
The bot's own Python setup stays the same.
`speech/uv.lock` pins the packages for the CPU-only runtime.
This setup picks no GPU package or inference provider.

Files go in `~/.local/share/kokoro` by default:

- `kokoro-v1.0.onnx`: the full-precision upstream model, which supports English.
- `voices-v1.0.bin`: the upstream voice pack. It includes `af_heart`.
- `runtime/`: a separate Python setup shared by runs of the worker.

`KOKORO_ASSETS=/absolute/path` sets this path for both scripts.
You can point it at files that work with this model instead of fetching them again.
Setup checks the SHA-256 digests from the upstream `model-files-v1.1` release.
If a file exists but has the wrong digest, setup fails. It does not replace that file.
New downloads use temp files in the target folder.
Setup checks them before it renames them. Later runs reuse files that pass the check.
The model and voices need about 354 MB.
Allow more space for Python and the usual Nix/uv caches.
No sudo or system rebuild is needed.

Setup writes to `~/.local/share/kokoro`, a shared location other projects can reuse.

## How to use one long-lived process

Start **one** process and keep it alive.
Do not start a worker for each answer.
Wait for its first stdout JSON line:

```json
{"ready":true,"startup_secs":1.1,"provider":"CPUExecutionProvider"}
```

Send one UTF-8 JSON object per stdin line:

```json
{"id":"answer-1","text":"the water is warm.","voice":"af_heart","speed":1}
```

`id` must be a string or integer.
`text` must not be blank. Its limit is 4000 characters.
Defaults are voice `af_heart`, speed 1 and English `en-us`.
Speed must be finite and from 0.5 to 2.
Use only voices in the installed pack.
The caller must clean the text first.
This worker does not parse Discord markup or mentions.
Do not send login data or secrets.

Each request that gets a slot returns one stdout JSON object with these fields:

- `id`, `ok: true`, `wav_base64`: a full mono PCM16 WAV, encoded as base64.
- `sample_rate`, `duration_secs`: measured from the real samples.
- `queue_secs`: time spent waiting for the one speech thread.
- `synthesis_secs`: time in the engine. This includes phonemization and synthesis.
- `wav_encoding_secs`: time to form PCM, WAV and base64. It excludes Opus and upload time.

The code selects the CPU provider. By default, it uses two intra-op threads and one inter-op thread.
`./speech/run.sh --threads N` accepts 1 through 8.
Speech and model load work runs outside the event loop.
The one model instance stays warm until stdin closes.
At EOF, the worker finishes the requests it took, then exits.
An abrupt stop loses replies that are not done.
If the caller is unsure whether its upload worked, it must not blindly retry the request.

The worker takes **one active job and at most three waiting**.
Extra requests get `{"id":"...","ok":false,"error":"busy"}` at once.
Bad input, such as a voice that is not in the pack, returns `invalid_request`.
Other engine errors return `synthesis_failed`.
Bad JSON has a null id.
Speech does not retry on its own.
If a Python API caller cancels, the slot stays in use until the real thread ends.
A failed job frees its slot. Later jobs can still work.

Read stdout all the time and match replies by id.
A busy reply can arrive before replies for earlier jobs.
Do not reuse an id until its job is done.
Use stderr only for logs, not as part of the data format.
The worker writes no local clip files. WAV bytes stay in memory and the process pipe.
The caller must not log or keep `wav_base64`.
It must handle shutdown and a worker that fails before it is ready.
The worker has no network listener or login surface.

Python clients in this setup can import `Worker` from `speech/worker.py`.
It offers `start`, `synthesize` and `close`.
The bot can use a subprocess instead. This keeps its own Python packages unchanged.

## How to measure it and what that proves

Start a fresh worker. Record the time from launch to ready and `startup_secs`.
Send clean fallback text, empty-reply fallback text and chat sentences.
Repeat them without a restart.
Decode WAV in memory. Check its channels, sample width, rate, frame count and length.
Check that the clip is not silent.
Compare `synthesis_secs / duration_secs`, the real-time factor.
Do not compare clip length with a full request time that mixes stages.

To check load sharing, time a local llama.cpp reply alone and then during speech.
Use the same fixed prompt and seed, 256 predicted tokens and no prompt cache.
Wait for the first streamed model token before speech starts.
Check that the model keeps running throughout speech.
Do not change the model service or use bot chats.
Send a burst of six requests. Four should finish and two should return busy.
Send a valid request after bad input, and again after an engine error, to check recovery.
These checks need no Discord posts.

Worker times exclude model text and its checks, Opus conversion, Discord upload and playback.
“Cold” here means a new process. It does not mean a cleared OS file cache.
Small samples do not prove a latency SLA or show streaming output.
They do not prove that audio sounds good or that speech never competes with the model.

### Desktop test on 5 November 2026

The test date uses Singapore time. The CPU was a Ryzen 7 5800X.
The test used `af_heart`, speed 1, two CPU threads and the full-precision model.
The bot and local model services stayed active. Their settings did not change.
Two full benchmark runs passed. These results are from the final Nix-interpreter run:

| Test | Result |
| --- | --- |
| Fresh process engine and import startup | 1.231 s |
| Fresh process ready, with SSH and Nix launch | 1.993 s |
| First speech after startup | 1.412 s for 4.277 s audio |
| Next five idle speech jobs | 1.265–1.441 s for 3.862–4.277 s audio |
| Three speech jobs while the model made text | 1.311–1.461 s for 3.862–4.277 s audio |
| Speech real-time factor, all nine calls | 0.318–0.342 |
| WAV/base64 work | less than 0.4 ms per clip |
| Six-request burst | four valid WAVs, two busy replies |
| Wait in the burst queue | about 0, 1.419, 2.799, 4.189 s |
| Model alone, 256 output tokens | 33.49 tokens/s, 7.643 s to make text |
| Same model request with speech | 33.07 tokens/s, 7.740 s to make text |

All nine normal clips and the four burst clips that got slots decoded as mono 24 kHz PCM16 WAV.
Their frame-based lengths matched the returned lengths. Their peaks and RMS were nonzero.
An empty request and a voice not in the pack returned errors.
The next valid request made a 1.390 s WAV. The worker wrote no clip files.
A first-token signal from the model proved that the work did overlap.
The model kept making text until all three speech clips were done.

In this one paired test, model throughput fell about 1.3%.
This is not a controlled study of how they compete for CPU time.
More runs, longer answers and other bot work at the same time may give different results.
These short clips take less time to make than to play.
The test did not cover the full wait for a Discord reply.
It did not check audible playback, pronunciation, Opus conversion or Discord output.

## Where the bot takes over

The bot sends final text first. It then queues native 48 kHz Opus/Ogg voice posts with a waveform.
It cleans speech text, checks access, handles errors and keeps audio in memory.
It never makes speech on the bot's event loop.
A live post with separate consent is needed to check how it looks and sounds in Discord.

### Settings the bot reads

The bot starts the worker and reads these environment variables in `friendbot/kokoro.py`:

| Variable | Default | What it sets |
| --- | --- | --- |
| `KOKORO_ENABLED` | `1` | Set to `0` or `false` to disable the local Kokoro subprocess on low-RAM VMs. |
| `KOKORO_COMMAND` | Auto-detected (`KOKORO_ASSETS/runtime/bin/python`, `speech/.venv`, `speech/run.sh`, or `nix develop`) | Overrides the command that starts the worker. |
| `KOKORO_ASSETS` | `~/.local/share/kokoro` | Folder holding `kokoro-v1.0.onnx`, `voices-v1.0.bin` and `runtime/`. |
| `KOKORO_THREADS` | `min(2, cpu_count)` (1–8) | ONNX intra-op thread count passed to `speech/worker.py`. |
| `KOKORO_VOICE` | `am_onyx` | The voice for the capybara's own words. |
| `KOKORO_NARRATOR_VOICE` | `af_heart` | The voice for narrator parts. |
| `KOKORO_PITCH_SEMITONES` | `-2` | The pitch change in semitones for the capybara's words. Narrator parts keep their pitch. |
| `KOKORO_SPEED` | `0.8` | The speed of the capybara's words. |
| `KOKORO_NARRATOR_SPEED` | `1` | The speed of narrator parts. |
| `KOKORO_FFMPEG` | `ffmpeg` | The FFmpeg program that changes the pitch and makes the Opus clips. |

When a persona speaks, its own voice, pitch and speed from `personas.py` replace `KOKORO_VOICE`, `KOKORO_PITCH_SEMITONES` and `KOKORO_SPEED`.
The worker scripts read `KOKORO_ASSETS`, as the install steps above say.

### The desktop service

The desktop runs the bot as `discord-bot.service`.
The dotfiles repository declares it in `machines/desktop.nix`.
The service sets `KOKORO_ASSETS`, `KOKORO_COMMAND` and `KOKORO_FFMPEG`.
Its `KOKORO_COMMAND` starts this worker from the speech shell of the bot's checkout, so the worker does not use the bot's Python.
Its `KOKORO_FFMPEG` points to an FFmpeg from nixpkgs, so the service does not depend on an interactive PATH.
The other settings use their defaults.
Change the service in the dotfiles repository, not in this project.

## Sources

- [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx)
- [Pinned model/voice release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1)
- [Kokoro model and voice information](https://huggingface.co/hexgrad/Kokoro-82M)

Kokoro ONNX uses the MIT license.
The upstream model uses the Apache-2.0 license.
