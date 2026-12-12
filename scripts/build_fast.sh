#!/usr/bin/env bash
# Build libcapyfast native SIMD/bit-parallel kernel library for the current host.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${ROOT}/friendbot/_fast.c"
OS="$(uname -s)"
ARCH="$(uname -m)"

if [[ "${OS}" == "Darwin" ]]; then
  OUT="${ROOT}/friendbot/libcapyfast.dylib"
  CC="${CC:-cc}"
  FLAGS=(-O3 -funroll-loops -fno-math-errno -shared -fPIC)
else
  OUT="${ROOT}/friendbot/libcapyfast.so"
  CC="${CC:-gcc}"
  if [[ "${ARCH}" == "x86_64" ]]; then
    # Target Zen 3 / AVX2+FMA3+BMI1+BMI2+POPCNT when supported, else generic x86-64
    if grep -qE '\bavx2\b' /proc/cpuinfo 2>/dev/null; then
      FLAGS=(-O3 -march=native -mavx2 -mfma -mbmi -mbmi2 -mpopcnt -funroll-loops -fno-math-errno -shared -fPIC)
    else
      FLAGS=(-O3 -funroll-loops -fno-math-errno -shared -fPIC)
    fi
  else
    FLAGS=(-O3 -funroll-loops -fno-math-errno -shared -fPIC)
  fi
fi

echo "==> Building ${OUT} with ${CC} ${FLAGS[*]}"
"${CC}" "${FLAGS[@]}" -o "${OUT}" "${SRC}" -lm -lpthread
echo "==> Built ${OUT}"
