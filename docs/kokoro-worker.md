# Shared desktop CPU speech worker

This is the shared synthesis worker from piece 1 of DIB-4's approved Kokoro
plan. The bot integration is documented in [Native Kokoro answers](native-speech.md).
Worker setup changes no model configuration, credentials, services, dotfiles
or vid files.

## Install once, share the assets

From this project on the desktop:

```sh
nix develop .#speech -c ./speech/setup.sh
nix develop .#speech -c ./speech/run.sh
```

The isolated speech shell declares Python 3.12, uv, curl, coreutils and the C++
runtime required by ONNX wheels on NixOS. The bot's existing Python environment
and default check shell stay unchanged. `speech/uv.lock` pins the CPU-only
runtime dependency set; no GPU package or inference provider is selected.

Assets default to `~/.local/share/kokoro`:

- `kokoro-v1.0.onnx`: upstream full-precision English-compatible model.
- `voices-v1.0.bin`: upstream voice pack, including `af_heart`.
- `runtime/`: isolated Python environment shared by worker invocations.

`KOKORO_ASSETS=/absolute/path` overrides this location for both scripts. Point
it at compatible existing assets rather than downloading another copy. Setup
checks the SHA-256 digests published with the upstream `model-files-v1.1`
release. Existing files with different digests cause an error, not replacement.
New downloads use temporary files in the destination directory and are renamed
only after verification. Setup reuses verified files on subsequent runs.
It needs about 354 MB for model/voice assets, plus the Python environment and
normal Nix/uv caches. It requires no sudo or system rebuild.

The approved plan mentioned `~/.cache/vid`. That location, `~/src/vid`,
`~/.cache/kokoro` and `~/.local/share/kokoro` were absent in the desktop
inspection. This provisions the latter as a neutral shared location. It does
not relocate or reconfigure vid. Other projects may opt into these assets.

## Persistent subprocess contract

Start **one** process and keep it alive; do not launch a worker per answer.
Wait for its first stdout JSON line:

```json
{"ready":true,"startup_secs":1.1,"provider":"CPUExecutionProvider"}
```

Send one UTF-8 JSON object per stdin line:

```json
{"id":"answer-1","text":"the water is warm.","voice":"af_heart","speed":1}
```

`id` must be a string or integer. `text` must be nonblank and at most 4000
characters. Defaults are voice `af_heart`, speed 1, English `en-us`. Speed must
be finite and between 0.5 and 2. Choose only voices present in the installed
voice pack. Caller-provided text must already be sanitized; this worker does
not interpret Discord formatting or mentions. Do not send credentials.

Each accepted request returns one stdout JSON object containing:

- `id`, `ok: true`, `wav_base64`: a complete, base64-encoded mono PCM16 WAV.
- `sample_rate`, `duration_secs`: measured from the actual samples.
- `queue_secs`: time waiting for the sole synthesis thread.
- `synthesis_secs`: engine time, including phonemization and synthesis.
- `wav_encoding_secs`: PCM/WAV/base64 preparation, not Opus encoding or upload.

The CPU provider is explicit, with two intra-op threads and one inter-op
thread by default. `./speech/run.sh --threads N` accepts 1 through 8. Synthesis
and model loading run outside the event loop. The single model instance stays
warm until stdin closes. EOF drains accepted requests and exits. Abrupt process
termination loses outstanding responses; the caller must not blindly replay
requests after an uncertain upload in its own layer.

The worker admits **one active job and at most three waiting**. Extra requests
return `{"id":"...","ok":false,"error":"busy"}` immediately. Invalid input
returns `invalid_request`, including unsupported voices; other engine failures
return `synthesis_failed`. Invalid
JSON has a null id. There is no automatic synthesis retry. Cancellation by a
Python API caller does not release admission capacity until the actual thread
finishes. Failures release their slot and later requests can succeed.

Read stdout continuously and correlate responses by id: a busy response can
precede the earlier accepted requests. Keep ids unique while outstanding.
Use stderr only for diagnostics, never as protocol data. The worker writes no
local clip files; WAV bytes exist in memory and the subprocess pipe only.
The integration must avoid logging or retaining `wav_base64`, manage process
shutdown and handle a worker that fails before readiness. There is no network
listener or authentication surface in this worker.

The importable `Worker` in `speech/worker.py` offers `start`, `synthesize` and
`close` for clients already using this Python environment. The bot can instead
use the subprocess so its own Python dependencies do not change.

## Measurement procedure and limits

Start a fresh worker, record process-to-ready and `startup_secs`, then send
representative sanitized fallback, empty-reply fallback and conversational
sentences repeatedly without restarting. Decode WAV in memory and check its
channels, sample width, rate, frame count, duration and non-silence. Compare
`synthesis_secs / duration_secs` (real-time factor), not audio duration against
an unseparated end-to-end request time.

For contention, compare an isolated local llama.cpp completion with the same
fixed prompt, seed, 256 predicted tokens and no prompt cache while synthesizing.
Wait for the first streamed model token before starting speech; confirm the
model remains running throughout speech. Do not change the model service or
use bot conversations. Send a burst of six requests: four should complete and
two should return busy. Follow an invalid request and an engine failure with a
valid request to check recovery. No Discord posting is needed for these checks.

The worker's metrics exclude language generation/checking, Opus conversion,
Discord upload and playback. Cold here means a new process, not a purged OS
filesystem cache. Small sample comparisons do not establish a latency SLA,
streaming output, perceptual audio quality or absence of model contention.

### Desktop measurement (5 November 2026, Singapore time)

Ryzen 7 5800X; `af_heart`, speed 1, two CPU threads, full-precision model.
The bot and local model services remained active with their settings unchanged.
Two full benchmark passes succeeded; these are the final Nix-interpreter pass:

| Measurement | Observed result |
| --- | --- |
| Fresh process engine/import startup | 1.231 s |
| Fresh process ready, including SSH and Nix launcher | 1.993 s |
| First synthesis after startup | 1.412 s for 4.277 s audio |
| Subsequent five idle syntheses | 1.265–1.441 s for 3.862–4.277 s audio |
| Three syntheses during model generation | 1.311–1.461 s for 3.862–4.277 s audio |
| Synthesis real-time factor, all nine calls | 0.318–0.342 |
| WAV/base64 preparation | less than 0.4 ms per clip |
| Six-request burst | four successful WAVs, two busy responses |
| Burst queue waiting | approximately 0, 1.419, 2.799, 4.189 s |
| Model alone, 256 output tokens | 33.49 tokens/s, 7.643 s generation |
| Same model request with speech | 33.07 tokens/s, 7.740 s generation |

All nine normal clips and the four admitted burst clips decoded as mono 24 kHz
PCM16 WAV; their measured frame durations matched the returned durations and
their peaks/RMS were nonzero. An empty request and an unsupported voice returned
errors, and a following valid request produced a 1.390 s WAV. No clip files
were written. A model first-token signal established real overlap, and model
generation remained active until all three concurrent clips finished.

In this one paired model comparison, throughput fell about 1.3%; this is not
a controlled contention study. Repeated runs, longer answers and concurrent
bot workloads may differ. These short clips synthesize faster than their
playback length, but the complete Discord reply delay is still unmeasured.
Audible playback, pronunciation, Opus conversion and Discord output were not
verified in this piece.

## Integration boundary

The bot integration preserves final text replies first, then queues native
48 kHz Opus/Ogg voice messages with a waveform. It sanitizes speech, checks
permissions, handles failures and keeps audio in memory. It never synthesizes
on the bot's event loop. Native Discord appearance and audible playback need
a separately approved live posting test.

A permanent service environment belongs in dotfiles `machines/desktop.nix`:
declare this isolated runtime/launcher, shared asset access and FFmpeg rather
than relying on interactive PATH or the bot Python. This project does not edit
that flake, enable a service or perform a desktop rebuild. A captain-controlled
rebuild can follow the separately reviewed deployment change.

## Checks and upstream

The ordinary project gate covers worker types, lint and deterministic admission,
cancellation and failure tests without downloading a model:

```sh
nix develop -c ./scripts/check.sh
nix develop -c python -m pytest -q tests/test_speech_worker.py
```

- [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx)
- [Pinned model/voice release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1)
- [Kokoro model and voice information](https://huggingface.co/hexgrad/Kokoro-82M)

Kokoro ONNX is MIT-licensed; the upstream model is Apache-2.0-licensed.
