#!/usr/bin/env bash
set -eu
power10_source="${POWER10_CHECK_SOURCE:-git+https://github.com/yujieteo/power10-check@502925100c8d3b586662d0d87caa6531dbe8676c}"
cd "$(dirname "$0")/.."
all=$(git ls-files)
readarray -t tracked <<<"${all}"
files=()
shells=()
for f in "${tracked[@]}"; do
  [[ ${f} == *.py ]] && files+=("${f}")
  [[ -f ${f} ]] || continue
  read -r first <"${f}" || true
  if [[ ${f} == *.sh || ${first} =~ ^#!.*[/\ ](sh|bash|ksh)(\ |$) ]]; then
    shells+=("${f}")
  fi
done
ruff check "${files[@]}"
ruff format --check "${files[@]}"
pyright "${files[@]}"
python scripts/no_comments.py "${files[@]}"
uvx --from "${power10_source}" power10-check --require-version 0.1.0
uvx --from shellcheck-py==0.11.0.1 shellcheck -o all "${shells[@]}"
python -m pytest -q
