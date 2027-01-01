#!/usr/bin/env bash
# Runs the page and the API, shut in with only its own files. echo.service starts this with the
# settings in echo.env.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/Backend"
OWN="$ROOT/Backend/storage"
mkdir -p uploads "$OWN/tmp" "$OWN/cache" "$OWN/huggingface"

export PATH="$HOME/.local/bin:$PATH"
FFMPEG="$(command -v ffmpeg)" || { echo "ffmpeg is needed, but isn't installed." >&2; exit 1; }

export REDIS_URL="redis://127.0.0.1:$REDIS_PORT/0"
# Everything that programs like to put into the home folder
export HOME="$OWN" TMPDIR="$OWN/tmp" XDG_CACHE_HOME="$OWN/cache" NUMBA_CACHE_DIR="$OWN/cache/numba"
export HF_HOME="$OWN/huggingface" HF_HUB_DISABLE_TELEMETRY=1
unset DBUS_SESSION_BUS_ADDRESS XDG_RUNTIME_DIR SSH_AUTH_SOCK

# The language model of the assistant, if there is one on this computer
ASSISTANT=()
if [[ "${ASSISTANT_URL:-}" =~ ^http://(127\.0\.0\.1|localhost):([0-9]+)/?$ ]]; then ASSISTANT=(--connect "${BASH_REMATCH[2]}"); fi

exec python3 "$ROOT/deploy/sandbox.py" \
  --read /usr --read /bin --read /sbin --read /lib --read /lib64 --read /etc --read /opt \
  --read /sys --read /run/systemd/resolve --read /run/nvidia-persistenced \
  --write /dev --write /proc \
  --read "$ROOT" --read "$(readlink -f data)" --read "$(readlink -f .venv)" --read "$(readlink -f "$FFMPEG")" \
  --write "$(readlink -f uploads)" --write "$(readlink -f storage)" \
  --bind "$PORT" --connect "$REDIS_PORT" --connect 443 --connect 53 "${ASSISTANT[@]}" -- \
  .venv/bin/python -m uvicorn app.site:site --host 127.0.0.1 --port "$PORT" \
  --no-access-log --no-proxy-headers --timeout-graceful-shutdown 10
