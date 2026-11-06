#!/usr/bin/env bash
set -eu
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
scripts/power10-check
uvx --from shellcheck-py==0.11.0.1 shellcheck -o all "${shells[@]}"
tests/test-git-version.sh
python -m pytest -q
