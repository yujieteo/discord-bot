#!/usr/bin/env bash
# Safe pre-flight + checkpoint-resume deploy script for Capyslop on desktop.
# Runs local & remote syntax/test gates before restarting discord-bot.service,
# verifies readiness after restart, and rolls back automatically on boot failure.
set -euo pipefail

HOST="${CAPYSLOP_HOST:-desktop}"
REMOTE_DIR="${CAPYSLOP_REMOTE_DIR:-~/src/discord-bot}"
SERVICE="${CAPYSLOP_SERVICE:-discord-bot.service}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

echo "==> [1/5] Local pre-flight checks in ${ROOT}"
cd "${ROOT}"
ruff check friendbot tests bot.py
nix develop . -c python -m unittest discover -s tests -p "test_*.py" >/dev/null

echo "==> [2/5] Pushing current branch to origin"
git push origin HEAD

echo "==> [3/5] Fast-forwarding ${HOST}:${REMOTE_DIR} and running remote smoke gate"
PREV_REV="$(ssh -o BatchMode=yes "${HOST}" "cd ${REMOTE_DIR} && git rev-parse HEAD")"
echo "    previous rev on ${HOST}: ${PREV_REV}"

if ! ssh -o BatchMode=yes "${HOST}" "
  set -euo pipefail
  cd ${REMOTE_DIR}
  git pull --ff-only origin main
  mkdir -p ~/.local/share/discord-bot/gcroots
  nix develop . --profile ~/.local/share/discord-bot/gcroots/devshell --command true
  nix develop .#speech --profile ~/.local/share/discord-bot/gcroots/speech --command true
  nix build .#stable-diffusion-cpp -o ~/.local/share/discord-bot/gcroots/stable-diffusion-cpp
  nix-env -p ~/.local/share/discord-bot/gcroots/devshell --delete-generations +1 >/dev/null 2>&1 || true
  nix-env -p ~/.local/share/discord-bot/gcroots/speech --delete-generations +1 >/dev/null 2>&1 || true
  nix develop . -c python -m py_compile bot.py friendbot/*.py
  nix develop . -c python -m unittest tests/test_super.py tests/test_vc_features.py >/dev/null
"; then
  echo "!! Remote pre-flight failed; rolling back ${HOST} to ${PREV_REV} without restarting" >&2
  ssh -o BatchMode=yes "${HOST}" "cd ${REMOTE_DIR} && git reset --hard ${PREV_REV}"
  exit 1
fi

echo "==> [4/5] Graceful restart of ${SERVICE} (triggers VC/music session checkpoint & auto-resume)"
PREV_INVOCATION="$(ssh -o BatchMode=yes "${HOST}" "systemctl show -p InvocationID --value ${SERVICE}")"
ssh -o BatchMode=yes "${HOST}" "systemctl --no-ask-password restart ${SERVICE}"

echo "==> [5/5] Verifying ${SERVICE} readiness (rolling back to ${PREV_REV} on failure)"
READY=0
for _ in $(seq 1 20); do
  if ssh -o BatchMode=yes "${HOST}" "
    inv=\$(systemctl show -p InvocationID --value ${SERVICE})
    [ -n \"\${inv}\" ] && [ \"\${inv}\" != '${PREV_INVOCATION}' ] && \
    systemctl is-active --quiet ${SERVICE} && \
    journalctl _SYSTEMD_INVOCATION_ID=\"\${inv}\" --no-pager | grep -q 'online as '
  "; then
    READY=1
    break
  fi
  sleep 1
done

if [[ "${READY}" -ne 1 ]]; then
  echo "!! ${SERVICE} failed readiness check; rolling back to ${PREV_REV}" >&2
  ssh -o BatchMode=yes "${HOST}" "cd ${REMOTE_DIR} && git reset --hard ${PREV_REV} && systemctl --no-ask-password restart ${SERVICE}"
  exit 1
fi

echo "==> Deploy succeeded! ${SERVICE} is online at $(ssh -o BatchMode=yes "${HOST}" "cd ${REMOTE_DIR} && git rev-parse --short HEAD")"
