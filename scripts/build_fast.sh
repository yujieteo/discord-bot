#!/usr/bin/env bash
# Build libcapyfast native SIMD/bit-parallel kernel library for the current host.
# Pass --pgo to run 2-stage Profile-Guided Optimization + LTO on Linux/GCC.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${ROOT}/friendbot/_fast.c"
OS="$(uname -s)"
ARCH="$(uname -m)"
USE_PGO=0
if [[ "${1:-}" == "--pgo" ]]; then
  USE_PGO=1
fi

if [[ "${OS}" == "Darwin" ]]; then
  OUT="${ROOT}/friendbot/libcapyfast.dylib"
  CC="${CC:-cc}"
  FLAGS=(-O3 -funroll-loops -fno-math-errno -fno-trapping-math -shared -fPIC)
else
  OUT="${ROOT}/friendbot/libcapyfast.so"
  CC="${CC:-gcc}"
  if [[ "${ARCH}" == "x86_64" ]]; then
    # Target Zen 3 / AVX2+FMA3+BMI1+BMI2+POPCNT + LTO when supported
    if grep -qE '\bavx2\b' /proc/cpuinfo 2>/dev/null; then
      FLAGS=(
        -O3 -march=native -mavx2 -mfma -mbmi -mbmi2 -mpopcnt
        -mprefer-vector-width=256 -funroll-loops -fomit-frame-pointer
        -fno-math-errno -fno-trapping-math -flto -shared -fPIC
      )
    else
      FLAGS=(-O3 -funroll-loops -fno-math-errno -fno-trapping-math -flto -shared -fPIC)
    fi
  else
    FLAGS=(-O3 -funroll-loops -fno-math-errno -fno-trapping-math -flto -shared -fPIC)
  fi
fi

if [[ "${USE_PGO}" -eq 1 && "${OS}" != "Darwin" ]]; then
  PGO_DIR="$(mktemp -d "${TMPDIR:-/tmp}/capyfast-pgo-XXXXXX")"
  trap 'rm -rf "${PGO_DIR}"' EXIT
  echo "==> PGO Stage 1 (instrumented): ${OUT}"
  "${CC}" "${FLAGS[@]}" "-fprofile-generate=${PGO_DIR}" -o "${OUT}" "${SRC}" -lm -lpthread
  echo "==> PGO Stage 2 (training workload)"
  TRAIN_PY="${CAPY_TRAIN_PYTHON:-python3}"
  CAPYSLOP_FAST=1 "${TRAIN_PY}" "${ROOT}/scripts/bench_microarch.py" >/dev/null
  echo "==> PGO Stage 3 (optimized rebuild): ${OUT}"
  "${CC}" "${FLAGS[@]}" "-fprofile-use=${PGO_DIR}" -fprofile-correction -o "${OUT}" "${SRC}" -lm -lpthread
  echo "==> Built PGO+LTO ${OUT}"
else
  echo "==> Building ${OUT} with ${CC} ${FLAGS[*]}"
  "${CC}" "${FLAGS[@]}" -o "${OUT}" "${SRC}" -lm -lpthread
  echo "==> Built ${OUT}"
fi

EXACT_SRC="${ROOT}/friendbot/_wordle_exact.cpp"
if [[ -f "${EXACT_SRC}" ]]; then
  if [[ "${OS}" == "Darwin" ]]; then
    EXACT_OUT="${ROOT}/friendbot/libcapywordle.dylib"
    CXX="${CXX:-clang++}"
    EXACT_FLAGS=(-O3 -std=c++20 -flto -shared -fPIC)
  else
    EXACT_OUT="${ROOT}/friendbot/libcapywordle.so"
    CXX="${CXX:-g++}"
    if [[ "${ARCH}" == "x86_64" ]] && grep -qE '\bavx2\b' /proc/cpuinfo 2>/dev/null; then
      EXACT_FLAGS=(-O3 -std=c++20 -mavx2 -mbmi2 -mpopcnt -flto -shared -fPIC)
    else
      EXACT_FLAGS=(-O3 -std=c++20 -flto -shared -fPIC)
    fi
  fi
  echo "==> Building ${EXACT_OUT} with ${CXX} ${EXACT_FLAGS[*]}"
  "${CXX}" "${EXACT_FLAGS[@]}" -o "${EXACT_OUT}" "${EXACT_SRC}" -lpthread
  echo "==> Built ${EXACT_OUT}"
fi
