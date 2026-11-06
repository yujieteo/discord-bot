#!/usr/bin/env bash
set -euo pipefail
root=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
work=$(mktemp -d)
trap 'rm -rf "${work}"' EXIT
repo="${work}/repo"
mkdir -p "${repo}"
git -C "${repo}" -c init.defaultBranch=main init -q
git -C "${repo}" -c user.name=Test -c user.email=test@example.invalid commit --allow-empty -qm fixture
expected=$(git -C "${repo}" log -1 --format='%h (%cs)')
actual=$("${root}/scripts/git-version" "${repo}")
[[ "${actual}" = "${expected}" ]] || { echo 'git version does not match' >&2; exit 1; }
actual=$("${root}/scripts/git-version" "${work}")
[[ "${actual}" = unknown ]] || { echo 'missing repository should be unknown' >&2; exit 1; }
mkdir -p "${work}/empty-path"
actual=$(PATH="${work}/empty-path" /bin/sh "${root}/scripts/git-version" "${repo}")
[[ "${actual}" = unknown ]] || { echo 'missing git should be unknown' >&2; exit 1; }
printf '%s\n' 'git version checks passed'
