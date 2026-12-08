# Karaoke Worker & Lyric Beam Setup

Capyslop's karaoke pipeline runs out-of-the-box with pure Python + `ffmpeg`
(band-split mid/side stem separation, acoustic vocal-activity forced alignment,
Viterbi YIN melody extraction, and time-warped GCI TD-PSOLA singing synthesis).

For studio-grade neural source separation (**Demucs `htdemucs`**), CTC phoneme/word
forced alignment (**`torchaudio` MMS_FA**), and **pYIN** reference pitch tracking,
you can optionally enable the isolated ML worker under `karaoke/`.

## Optional ML Worker

```sh
cd karaoke
uv sync
export KARAOKE_WORKER_CMD="$PWD/.venv/bin/python $PWD/worker.py"
```

When `KARAOKE_WORKER_CMD` is set, `friendbot/karaoke_worker.py` delegates stem
separation, CTC forced alignment, and F0 extraction to `karaoke/worker.py` and
falls back automatically to the built-in DSP pipeline if the worker is unavailable.

## Clock-Synced 60 fps Lyric Beam Server

When `?karaoke` starts, Capyslop launches its `aiohttp` WebSocket/SSE stage server:

- `KARAOKE_STAGE_HOST` — bind address (default `127.0.0.1`)
- `KARAOKE_STAGE_PORT` — bind port (default `8765`)
- `KARAOKE_STAGE_PUBLIC_URL` — optional public base URL (e.g., behind a reverse proxy or Tailscale/Cloudflare tunnel) shown in Discord cards

Viewers open `<base>/karaoke/<guild_id>` for 60 fps word-level highlight sweeps
anchored directly to `VoiceMixer`'s 48 kHz PCM frame clock, with Cristian/NTP RTT
sync and a per-listener `±ms` Discord VC playout-latency slider.
