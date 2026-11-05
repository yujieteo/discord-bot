#!/usr/bin/env bash
set -euo pipefail
models=${IMAGE_MODELS:-${HOME}/.local/share/discord-bot/models}
mkdir -p "${models}"
fetch() (
  name=$1 url=$2 expected=$3
  if test -e "${models}/${name}"; then
    actual=$(sha256sum "${models}/${name}" | cut -d ' ' -f 1)
    test "${actual}" = "${expected}" || { echo "Incompatible existing model: ${name}" >&2; exit 1; }
    return
  fi
  temporary=$(mktemp "${models}/.download.XXXXXX")
  trap 'rm -f "$temporary"' EXIT
  curl --fail --location --output "${temporary}" "${url}"
  actual=$(sha256sum "${temporary}" | cut -d ' ' -f 1)
  test "${actual}" = "${expected}" || { echo "Checksum mismatch: ${name}" >&2; exit 1; }
  mv -n "${temporary}" "${models}/${name}"
)
fetch sd_turbo.safetensors https://huggingface.co/stabilityai/sd-turbo/resolve/main/sd_turbo.safetensors 3f067a1b943cf162f2b8f8588f6cf5824bd5b4c7d1d88d87164b9ca123616549
fetch taesd.safetensors https://huggingface.co/madebyollin/taesd/resolve/main/diffusion_pytorch_model.safetensors db169d69145ec4ff064e49d99c95fa05d3eb04ee453de35824a6d0f325513549
