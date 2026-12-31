# Deploy Capyslop on Oracle Cloud (OCI)

Capyslop runs cleanly on standard Ubuntu/Debian Oracle Cloud instances without Nix, supporting both **ARM64 (Ampere A1)** and **x86_64 (E2/E4/Standard)**.

## 1. Recommended OCI Shapes

| Shape | Specs | Recommended Profile |
| --- | --- | --- |
| **VM.Standard.A1.Flex** (Always Free ARM64) | 4 OCPU / 24 GB RAM, Ubuntu 24.04 ARM64 | Full local stack: Bot + Kokoro CPU TTS (`KOKORO_THREADS=2`) + local SD-Turbo (`IMAGE_BACKEND=local`, `IMAGE_THREADS=3`) + Typst math + native NEON kernels |
| **VM.Standard.E2.1.Micro** (Always Free x86_64) | 1 OCPU / 1 GB RAM, Ubuntu 24.04 x86_64 | Lightweight cloud profile: add 2 GB swap, set `IMAGE_BACKEND=gemini`, `KOKORO_ENABLED=0`, `LLM_FALLBACK_GEMINI=1`, `VOICE_FALLBACK_GEMINI=1` with `GEMINI_API_KEY` |

For **E2.1.Micro**, create a 2 GB swapfile before installing:

```bash
sudo fallocate -l 2G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 2. Discord Developer Portal Setup

1. Create an application and bot at [Discord Developer Portal](https://discord.com/developers/applications).
2. Under **Bot → Privileged Gateway Intents**, enable:
   - **Message Content Intent**
   - **Server Members Intent**
3. Under **OAuth2 → URL Generator**, select `bot` and `applications.commands`, then grant:
   - `View Channels`, `Send Messages`, `Send Messages in Threads`, `Attach Files`, `Read Message History`, `Add Reactions`, `Manage Messages` (for tidy/purge), `Connect`, `Speak`, and `Send Voice Messages`.
4. Copy the bot token.

## 3. One-Command Bootstrap

Clone the repository and run `deploy/oracle/install.sh`.

**Ampere A1 (4 OCPU / 24 GB RAM — full local Voice + Image + Math):**

```bash
git clone <your-repo-url> ~/discord-bot
cd ~/discord-bot
./deploy/oracle/install.sh --all
```

**E2.1.Micro (1 OCPU / 1 GB RAM — Gemini cloud LLM/Voice/Image):**

```bash
git clone <your-repo-url> ~/discord-bot
cd ~/discord-bot
./deploy/oracle/install.sh --with-native --with-systemd
```

## 4. Configure `capyslop.env`

Edit `~/.config/discord-bot/capyslop.env` (created with `chmod 600` from `deploy/oracle/.env.example`):

- Set `DISCORD_TOKEN=<your-bot-token>`.
- Keep `ALLOWED_CHANNELS=none` and `SUPER_GUILD_IDS=*` (or restrict to specific guild/channel IDs).
- Set `BOT_OWNER_NAME=<your-handle>` and `PURGE_TESTER_USER_ID=0`.
- **LLM**: either set `GEMINI_API_KEY=...` with `LLM_FALLBACK_GEMINI=1` (and empty `LLM_URL=`), or point `LLM_URL` + `LLM_API_KEY` + `LLM_MODEL` to any OpenAI-compatible API / local `llama-server`.
- **Voice**:
  - Ampere A1: `KOKORO_ENABLED=1`, `KOKORO_THREADS=2` (uses `~/.local/share/kokoro` installed by `--with-kokoro`).
  - E2.1.Micro: `KOKORO_ENABLED=0`, `VOICE_FALLBACK_GEMINI=1`, `GEMINI_API_KEY=...`.
- **Image**:
  - Ampere A1 with `--with-sd`: `IMAGE_BACKEND=auto` (or `local`), `IMAGE_THREADS=3`, `IMAGE_SIZE=256`, `IMAGE_STEPS=1`.
  - E2.1.Micro / Gemini cloud: `IMAGE_BACKEND=gemini`, `GEMINI_API_KEY=...`, `GEMINI_IMAGE_MODEL=models/gemini-2.5-flash-image`.

## 5. Verify with Preflight Doctor

```bash
set -a; source ~/.config/discord-bot/capyslop.env; set +a
.venv/bin/python scripts/doctor.py
```

For machine-readable output:

```bash
.venv/bin/python scripts/doctor.py --json
```

All required checks (`discord.token`, `discord.sqlite_db`, `python.interpreter`, `python.discord`, `python.davey`, `python.nacl`, `python.libopus`, `media.ffmpeg`) should report `PASS`.

## 6. Enable & Run via systemd

```bash
systemctl --user enable --now capyslop.service
sudo loginctl enable-linger "$USER"
journalctl --user -u capyslop.service -f
```

`capyslop.service` uses `TimeoutStopSec=30` so graceful shutdown checkpoints active voice sessions cleanly. You can also launch interactively with `./run.sh` (automatically loads `~/.config/discord-bot/capyslop.env` and uses `.venv/bin/python` when `nix` is absent).

## 7. Optional OCI Networking & Object Storage

- **Karaoke Web Stage**: keep `KARAOKE_STAGE_HOST=127.0.0.1` and `KARAOKE_STAGE_PORT=18765`, put Caddy or Nginx with TLS in front of it, set `KARAOKE_STAGE_PUBLIC_URL=https://stage.example.com`, and allow TCP 443 in both your OCI VCN Security List and host firewall (`ufw`/`iptables`).
- **Clips Storage (OCI Object Storage S3-Compatible API)**: generate an OCI Customer Secret Key in the OCI Console and set `CLIPS_S3_ENDPOINT=https://<namespace>.compat.objectstorage.<region>.oraclecloud.com`, `CLIPS_S3_REGION`, `CLIPS_S3_BUCKET`, `CLIPS_S3_ACCESS_KEY`, and `CLIPS_S3_SECRET_KEY`.
