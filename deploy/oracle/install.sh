#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ARCH="$(uname -m)"
WITH_KOKORO=0
WITH_SD=0
WITH_MATH=0
WITH_NATIVE=0
WITH_SYSTEMD=0
SKIP_APT=0

usage() {
  cat <<'EOF'
Usage: ./deploy/oracle/install.sh [options]

Idempotent Ubuntu/Debian bootstrap installer for Capyslop on Oracle Cloud (ARM64 & x86_64).

Options:
  --with-kokoro   Download Kokoro ONNX weights and create isolated Python 3.12 speech runtime
  --with-sd       Build stable-diffusion.cpp sd-server from source and fetch SD-Turbo + TAESD weights
  --with-math     Install Typst CLI and verify poppler-utils for ?math rendering
  --with-native   Compile native SIMD/NEON kernels (libcapyfast.so + libcapywordle.so)
  --with-systemd  Install systemd user unit (~/.config/systemd/user/capyslop.service)
  --all           Enable --with-kokoro --with-sd --with-math --with-native --with-systemd
  --skip-apt      Skip apt-get system package installation
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-kokoro) WITH_KOKORO=1 ;;
    --with-sd) WITH_SD=1 ;;
    --with-math) WITH_MATH=1 ;;
    --with-native) WITH_NATIVE=1 ;;
    --with-systemd) WITH_SYSTEMD=1 ;;
    --all)
      WITH_KOKORO=1
      WITH_SD=1
      WITH_MATH=1
      WITH_NATIVE=1
      WITH_SYSTEMD=1
      ;;
    --skip-apt) SKIP_APT=1 ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
  shift
done

export PATH="${HOME}/.local/bin:${PATH}"

echo "==> Capyslop OCI bootstrap (repo=${ROOT}, arch=${ARCH})"

if [[ "${SKIP_APT}" -eq 0 ]] && command -v apt-get >/dev/null 2>&1; then
  SUDO=""
  if [[ "$(id -u)" -ne 0 ]] && command -v sudo >/dev/null 2>&1; then
    SUDO="sudo"
  fi
  echo "==> Installing system dependencies via apt-get"
  ${SUDO} apt-get update -qq
  ${SUDO} apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    build-essential \
    cmake \
    ffmpeg \
    libopus0 \
    libstdc++6 \
    poppler-utils \
    python3 \
    python3-dev \
    python3-venv \
    xz-utils
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "==> Installing uv into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${PATH}"
fi

echo "==> Creating/updating Python virtual environment (.venv)"
cd "${ROOT}"
if [[ ! -d "${ROOT}/.venv" ]]; then
  uv venv --python 3.12 "${ROOT}/.venv"
fi
if grep -q '^\[project\]' "${ROOT}/pyproject.toml" 2>/dev/null; then
  UV_PROJECT_ENVIRONMENT="${ROOT}/.venv" uv sync --no-install-project
else
  uv pip install --python "${ROOT}/.venv/bin/python" \
    "discord.py[voice]>=2.7.1" \
    "psutil>=6.0" \
    "sympy>=1.13" \
    "yt-dlp>=2025.1"
fi

if [[ "${WITH_NATIVE}" -eq 1 ]]; then
  echo "==> Building native C/C++ kernels"
  CAPY_TRAIN_PYTHON="${ROOT}/.venv/bin/python" "${ROOT}/scripts/build_fast.sh"
fi

if [[ "${WITH_KOKORO}" -eq 1 ]]; then
  echo "==> Setting up Kokoro local CPU speech worker"
  "${ROOT}/speech/setup.sh"
fi

if [[ "${WITH_SD}" -eq 1 ]]; then
  echo "==> Building stable-diffusion.cpp sd-server (${ARCH})"
  SD_CACHE="${XDG_CACHE_HOME:-${HOME}/.cache}/capyslop/stable-diffusion.cpp"
  mkdir -p "$(dirname "${SD_CACHE}")" "${HOME}/.local/bin"
  if [[ -d "${SD_CACHE}/.git" ]]; then
    git -C "${SD_CACHE}" pull --ff-only
    git -C "${SD_CACHE}" submodule update --init --recursive
  else
    git clone --recursive --depth 1 https://github.com/leejet/stable-diffusion.cpp.git "${SD_CACHE}"
  fi
  cmake -S "${SD_CACHE}" -B "${SD_CACHE}/build" -DCMAKE_BUILD_TYPE=Release
  JOBS="$(nproc 2>/dev/null || echo 2)"
  cmake --build "${SD_CACHE}/build" --config Release --target sd-server -j "${JOBS}"
  SD_BIN="$(find "${SD_CACHE}/build" -maxdepth 4 -type f -name sd-server -perm -111 | head -n 1)"
  if [[ -z "${SD_BIN}" ]]; then
    echo "Failed to locate compiled sd-server binary under ${SD_CACHE}/build" >&2
    exit 1
  fi
  install -m 0755 "${SD_BIN}" "${HOME}/.local/bin/sd-server"
  echo "==> Installed ${HOME}/.local/bin/sd-server"
  "${ROOT}/scripts/fetch-image-model.sh"
fi

if [[ "${WITH_MATH}" -eq 1 ]]; then
  if ! command -v typst >/dev/null 2>&1; then
    echo "==> Installing Typst CLI into ~/.local/bin"
    case "${ARCH}" in
      aarch64|arm64) TYPST_TARGET="aarch64-unknown-linux-musl" ;;
      x86_64|amd64) TYPST_TARGET="x86_64-unknown-linux-musl" ;;
      *)
        echo "Unsupported architecture for prebuilt Typst tarball: ${ARCH}" >&2
        exit 1
        ;;
    esac
    TMP_DIR="$(mktemp -d)"
    trap 'rm -rf "${TMP_DIR}"' EXIT
    curl -fsSL "https://github.com/typst/typst/releases/latest/download/typst-${TYPST_TARGET}.tar.xz" \
      -o "${TMP_DIR}/typst.tar.xz"
    tar -xJf "${TMP_DIR}/typst.tar.xz" -C "${TMP_DIR}"
    TYPST_BIN="$(find "${TMP_DIR}" -maxdepth 3 -type f -name typst | head -n 1)"
    mkdir -p "${HOME}/.local/bin"
    install -m 0755 "${TYPST_BIN}" "${HOME}/.local/bin/typst"
  fi
fi

ENV_DIR="${HOME}/.config/discord-bot"
ENV_FILE="${ENV_DIR}/capyslop.env"
mkdir -p "${ENV_DIR}"
if [[ ! -f "${ENV_FILE}" ]]; then
  cp "${ROOT}/deploy/oracle/.env.example" "${ENV_FILE}"
  chmod 600 "${ENV_FILE}"
  echo "==> Created ${ENV_FILE} (edit DISCORD_TOKEN before starting the bot)"
else
  echo "==> Keeping existing ${ENV_FILE}"
fi

if [[ "${WITH_SYSTEMD}" -eq 1 ]]; then
  UNIT_DIR="${HOME}/.config/systemd/user"
  mkdir -p "${UNIT_DIR}"
  sed "s|%h/discord-bot|${ROOT}|g" "${ROOT}/deploy/oracle/capyslop.service" \
    > "${UNIT_DIR}/capyslop.service"
  if command -v systemctl >/dev/null 2>&1; then
    systemctl --user daemon-reload || true
  fi
  echo "==> Installed ${UNIT_DIR}/capyslop.service"
  echo "    Enable and start after editing ${ENV_FILE}:"
  echo "      systemctl --user enable --now capyslop.service"
  echo "      sudo loginctl enable-linger \"${USER}\""
fi

echo "==> Running preflight diagnostics"
"${ROOT}/.venv/bin/python" "${ROOT}/scripts/doctor.py" || true
