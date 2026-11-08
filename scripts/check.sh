#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
all=$(git ls-files -co --exclude-standard) || exit 1
readarray -t tracked <<<"${all}"
files=()
shells=()
upstream_shells=()
for f in "${tracked[@]}"; do
  [[ -f ${f} ]] || continue
  [[ ${f} == *.py || ${f} == *.pyi ]] && files+=("${f}")
  first=
  if IFS= read -r first <"${f}"; then :; fi
  if [[ ${f} == *.sh || ${first} =~ ^#!.*[/\ ](sh|bash|ksh)(\ |$) ]]; then
    case "${f}" in
      bin/rules|bin/mdgrade) upstream_shells+=("${f}") ;;
      *) shells+=("${f}") ;;
    esac
  fi
done

failed=0
step() {
  local name=$1
  shift
  echo "== ${name}"
  if "$@"; then
    echo "ok: ${name}"
  else
    echo "FAILED: ${name}" >&2
    failed=$((failed + 1))
  fi
}

step Ruff ruff check "${files[@]}"
step Format ruff format --check "${files[@]}"
step Basedpyright basedpyright "${files[@]}"
step Comments python scripts/no_comments.py "${files[@]}"
step 'Python function sizes' python scripts/blueprint_python.py "${files[@]}"
step Blueprint scripts/blueprint-check
step ShellCheck uvx --from shellcheck-py==0.11.0.1 shellcheck -o all "${shells[@]}"
step 'Blueprint ShellCheck' uvx --from shellcheck-py==0.11.0.1 shellcheck \
  -x -o all -e SC1090,SC1091 "${upstream_shells[@]}"
step Version tests/test-git-version.sh
step Tests python -m pytest -q
[[ ${failed} -eq 0 ]] || { echo "checks: ${failed} step(s) failed" >&2; exit 1; }
echo 'checks: all steps passed'
