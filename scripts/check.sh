#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
files=$(git ls-files '*.py')
ruff check $files
ruff format --check $files
pyright $files
python scripts/no_comments.py $files
python -m pytest -q
