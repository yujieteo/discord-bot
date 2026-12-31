#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
assets=${KOKORO_ASSETS:-${HOME}/.local/share/kokoro}
mkdir -p "${assets}"
. scripts/fetch-checked.sh
release=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1
fetch() { fetch_checked "${assets}" "$1" "${release}/$1" "$2"; }
fetch kokoro-v1.0.onnx beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a
fetch voices-v1.0.bin bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
if python=$(command -v python3.12 2>/dev/null); then
  UV_PROJECT_ENVIRONMENT="${assets}/runtime" uv sync --project speech --frozen --python "${python}"
else
  UV_PROJECT_ENVIRONMENT="${assets}/runtime" uv sync --project speech --frozen --python 3.12
fi
