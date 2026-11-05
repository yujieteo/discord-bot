#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
assets=${KOKORO_ASSETS:-${HOME}/.local/share/kokoro}
mkdir -p "${assets}"
fetch() (
  name=$1 expected=$2
  if test -e "${assets}/${name}"; then
    actual=$(sha256sum "${assets}/${name}" | cut -d ' ' -f 1)
    test "${actual}" = "${expected}" || { echo "Incompatible existing asset: ${name}" >&2; exit 1; }
    return
  fi
  temporary=$(mktemp "${assets}/.download.XXXXXX")
  trap 'rm -f "$temporary"' EXIT
  curl --fail --location --output "${temporary}" "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/${name}"
  actual=$(sha256sum "${temporary}" | cut -d ' ' -f 1)
  test "${actual}" = "${expected}" || { rm -f "${temporary}"; echo "Checksum mismatch: ${name}" >&2; exit 1; }
  mv -n "${temporary}" "${assets}/${name}"
  rm -f "${temporary}"
)
fetch kokoro-v1.0.onnx beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a
fetch voices-v1.0.bin bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d
python=$(command -v python3.12)
UV_PROJECT_ENVIRONMENT="${assets}/runtime" uv sync --project speech --frozen --python "${python}"
