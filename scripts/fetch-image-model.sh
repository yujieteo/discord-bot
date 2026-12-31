#!/usr/bin/env bash
set -euo pipefail
models="${1:-${IMAGE_MODELS:-${HOME}/.local/share/discord-bot/models}}"
mkdir -p "${models}"
. "$(dirname "$0")/fetch-checked.sh"
fetch() { fetch_checked "${models}" "$1" "$2" "$3"; }
echo "Fetching SD-Turbo + TAESD weights into ${models}..."
fetch sd_turbo.safetensors https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors 3f067a1b943cf162f2b8f8588f6cf5824bd5b4c7d1d88d87164b9ca123616549
fetch taesd.safetensors https://huggingface.co/madebyollin/taesd/resolve/main/diffusion_pytorch_model.safetensors db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549
echo "Image models verified in ${models}."
