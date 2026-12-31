#!/usr/bin/env bash
# Build libcapyfast (ctypes ABI) and _capyfast_ext (CPython C-API METH_FASTCALL)
# native SIMD/bit-parallel kernel libraries for the current host.
# Pass --pgo to run 2-stage Profile-Guided Optimization + LTO on macOS (Clang) or Linux (GCC).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${ROOT}/friendbot/_fast.c"
EXT_SRC="${ROOT}/friendbot/_capyfast_ext.c"
OS="$(uname -s)"
ARCH="$(uname -m)"
USE_PGO=0
if [[ "${1:-}" == "--pgo" ]]; then
  USE_PGO=1
fi

TRAIN_PY="${CAPY_TRAIN_PYTHON:-python3}"

if [[ "${OS}" == "Darwin" ]]; then
  OUT="${ROOT}/friendbot/libcapyfast.dylib"
  # Unset Nix toolchain overrides so Apple Clang accepts -mcpu=native and xcrun finds llvm-profdata.
  CC_ENV=(env -u NIX_ENFORCE_NO_NATIVE -u DEVELOPER_DIR -u SDKROOT)
  if [[ -x "/usr/bin/clang" ]]; then
    CC="${CAPY_CC:-/usr/bin/clang}"
  else
    CC="${CC:-cc}"
  fi
  FLAGS=(-O3 -mcpu=native -flto -funroll-loops -fno-math-errno -fno-trapping-math -shared -fPIC)
  EXT_LINK=(-undefined dynamic_lookup)
else
  OUT="${ROOT}/friendbot/libcapyfast.so"
  CC_ENV=()
  CC="${CC:-gcc}"
  EXT_LINK=()
  if [[ "${ARCH}" == "x86_64" ]]; then
    if grep -qE '\bavx2\b' /proc/cpuinfo 2>/dev/null; then
      FLAGS=(
        -O3 -march=native -mavx2 -mfma -mbmi -mbmi2 -mpopcnt
        -mprefer-vector-width=256 -funroll-loops -fomit-frame-pointer
        -fno-math-errno -fno-trapping-math -flto -shared -fPIC
      )
    else
      FLAGS=(-O3 -funroll-loops -fno-math-errno -fno-trapping-math -flto -shared -fPIC)
    fi
  elif [[ "${ARCH}" == "aarch64" ]]; then
    if [[ -z "${NIX_ENFORCE_NO_NATIVE:-}" ]] && echo 'int main(void){return 0;}' | "${CC}" -x c -mcpu=native -fsyntax-only - >/dev/null 2>&1; then
      FLAGS=(-O3 -mcpu=native -funroll-loops -fno-math-errno -fno-trapping-math -flto -shared -fPIC)
    else
      FLAGS=(-O3 -funroll-loops -fno-math-errno -fno-trapping-math -flto -shared -fPIC)
    fi
  else
    FLAGS=(-O3 -funroll-loops -fno-math-errno -fno-trapping-math -flto -shared -fPIC)
  fi
fi

# Query active Python include path and extension suffix in isolated env so
# Nix PYTHONPATH / _PYTHON_SYSCONFIGDATA_NAME from another Python version
# can never mix 3.13 headers with a 3.14 EXT_SUFFIX (or vice versa).
PY_INC="$(env -u PYTHONPATH -u _PYTHON_SYSCONFIGDATA_NAME "${TRAIN_PY}" -I -c 'import sysconfig; print(sysconfig.get_path("include") or "")' 2>/dev/null || true)"
PY_EXT_SFX="$(env -u PYTHONPATH -u _PYTHON_SYSCONFIGDATA_NAME "${TRAIN_PY}" -I -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX") or ".so")' 2>/dev/null || true)"
BUILD_EXT=0
EXT_OUT=""
if [[ -n "${PY_INC}" && -f "${PY_INC}/Python.h" && -f "${EXT_SRC}" ]]; then
  BUILD_EXT=1
  EXT_OUT="${ROOT}/friendbot/_capyfast_ext${PY_EXT_SFX}"
fi

# Strip Nix's NIX_ENFORCE_NO_NATIVE / cross-version Python include injection
# when compiling _capyfast_ext so -march=native / -mcpu=native and exact Python
# headers are always used.
if [[ "${OS}" != "Darwin" ]]; then
  CC_ENV=(env -u NIX_ENFORCE_NO_NATIVE)
fi

BUILT_FAST=0
if [[ "${USE_PGO}" -eq 1 && "${OS}" == "Darwin" ]]; then
  LLVM_PROFDATA="$("${CC_ENV[@]}" /usr/bin/xcrun --find llvm-profdata 2>/dev/null || command -v llvm-profdata 2>/dev/null || true)"
  if [[ -n "${LLVM_PROFDATA}" ]]; then
    PGO_DIR="$(mktemp -d "${TMPDIR:-/tmp}/capyfast-pgo-XXXXXX")"
    trap 'rm -rf "${PGO_DIR}"' EXIT
    echo "==> Clang PGO Stage 1 (instrumented): ${OUT}"
    "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-fprofile-instr-generate=${PGO_DIR}/lib-%p.profraw" -o "${OUT}" "${SRC}" -lm -lpthread
    if [[ "${BUILD_EXT}" -eq 1 ]]; then
      echo "==> Clang PGO Stage 1 (instrumented): ${EXT_OUT}"
      "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-I${PY_INC}" "-I${ROOT}/friendbot" "${EXT_LINK[@]}" \
        "-fprofile-instr-generate=${PGO_DIR}/ext-%p.profraw" -o "${EXT_OUT}" "${EXT_SRC}" -lm -lpthread
    fi
    echo "==> Clang PGO Stage 2 (training workload)"
    CAPYSLOP_FAST=1 CAPY_FAST_LIB="${OUT}" "${TRAIN_PY}" "${ROOT}/scripts/bench_microarch.py" >/dev/null
    "${CC_ENV[@]}" "${LLVM_PROFDATA}" merge -output="${PGO_DIR}/merged.profdata" "${PGO_DIR}"/*.profraw
    echo "==> Clang PGO Stage 3 (optimized rebuild + LTO)"
    "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-fprofile-instr-use=${PGO_DIR}/merged.profdata" -Wno-profile-instr-unprofiled \
      -o "${OUT}" "${SRC}" -lm -lpthread
    if [[ "${BUILD_EXT}" -eq 1 ]]; then
      "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-I${PY_INC}" "-I${ROOT}/friendbot" "${EXT_LINK[@]}" \
        "-fprofile-instr-use=${PGO_DIR}/merged.profdata" -Wno-profile-instr-unprofiled \
        -o "${EXT_OUT}" "${EXT_SRC}" -lm -lpthread
      echo "==> Built Clang PGO+LTO ${EXT_OUT}"
    fi
    echo "==> Built Clang PGO+LTO ${OUT}"
    BUILT_FAST=1
  fi
fi

if [[ "${BUILT_FAST}" -eq 0 && "${USE_PGO}" -eq 1 && "${OS}" != "Darwin" ]]; then
  PGO_DIR="$(mktemp -d "${TMPDIR:-/tmp}/capyfast-pgo-XXXXXX")"
  trap 'rm -rf "${PGO_DIR}"' EXIT
  echo "==> GCC PGO Stage 1 (instrumented): ${OUT}"
  "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-fprofile-generate=${PGO_DIR}" -o "${OUT}" "${SRC}" -lm -lpthread
  if [[ "${BUILD_EXT}" -eq 1 ]]; then
    echo "==> GCC PGO Stage 1 (instrumented): ${EXT_OUT}"
    "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-I${PY_INC}" "-I${ROOT}/friendbot" "-fprofile-generate=${PGO_DIR}" \
      -o "${EXT_OUT}" "${EXT_SRC}" -lm -lpthread
  fi
  echo "==> GCC PGO Stage 2 (training workload)"
  if [[ -n "${CAPY_TRAIN_PYTHON:-}" ]]; then
    env -u PYTHONPATH -u _PYTHON_SYSCONFIGDATA_NAME CAPYSLOP_FAST=1 CAPY_FAST_LIB="${OUT}" \
      "${TRAIN_PY}" "${ROOT}/scripts/bench_microarch.py" >/dev/null
  else
    CAPYSLOP_FAST=1 CAPY_FAST_LIB="${OUT}" "${TRAIN_PY}" "${ROOT}/scripts/bench_microarch.py" >/dev/null
  fi
  echo "==> GCC PGO Stage 3 (optimized rebuild + LTO)"
  "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-fprofile-use=${PGO_DIR}" -fprofile-correction -o "${OUT}" "${SRC}" -lm -lpthread
  if [[ "${BUILD_EXT}" -eq 1 ]]; then
    "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-I${PY_INC}" "-I${ROOT}/friendbot" "-fprofile-use=${PGO_DIR}" -fprofile-correction \
      -o "${EXT_OUT}" "${EXT_SRC}" -lm -lpthread
    echo "==> Built GCC PGO+LTO ${EXT_OUT}"
  fi
  echo "==> Built GCC PGO+LTO ${OUT}"
elif [[ "${BUILT_FAST}" -eq 0 ]]; then
  echo "==> Building ${OUT} with ${CC} ${FLAGS[*]}"
  "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" -o "${OUT}" "${SRC}" -lm -lpthread
  if [[ "${BUILD_EXT}" -eq 1 ]]; then
    echo "==> Building ${EXT_OUT}"
    "${CC_ENV[@]}" "${CC}" "${FLAGS[@]}" "-I${PY_INC}" "-I${ROOT}/friendbot" "${EXT_LINK[@]}" \
      -o "${EXT_OUT}" "${EXT_SRC}" -lm -lpthread
    echo "==> Built ${EXT_OUT}"
  fi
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
    elif [[ "${ARCH}" == "aarch64" ]] && [[ -z "${NIX_ENFORCE_NO_NATIVE:-}" ]] && echo 'int main(){return 0;}' | "${CXX}" -x c++ -mcpu=native -fsyntax-only - >/dev/null 2>&1; then
      EXACT_FLAGS=(-O3 -std=c++20 -mcpu=native -flto -shared -fPIC)
    else
      EXACT_FLAGS=(-O3 -std=c++20 -flto -shared -fPIC)
    fi
  fi
  echo "==> Building ${EXACT_OUT} with ${CXX} ${EXACT_FLAGS[*]}"
  "${CXX}" "${EXACT_FLAGS[@]}" -o "${EXACT_OUT}" "${EXACT_SRC}" -lpthread
  echo "==> Built ${EXACT_OUT}"
fi
