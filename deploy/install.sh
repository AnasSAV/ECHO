#!/usr/bin/env bash
# Installs ECHO as services of your account that start with the computer, without Docker.
# Run it again after `git pull` to update a server.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNITS="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
export PATH="$HOME/.local/node/bin:$HOME/.local/bin:$PATH"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

for program in python3 npm redis-server ffmpeg systemctl curl; do
  command -v "$program" >/dev/null || { echo "$program is needed, but isn't installed." >&2; exit 1; }
done

cd "$ROOT"
[ -f deploy/echo.env ] || { cp deploy/echo.env.example deploy/echo.env; echo "Settings: deploy/echo.env"; }
PORT="$(sed -n 's/^PORT=//p' deploy/echo.env)"

echo "Python packages…"
[ -d Backend/.venv ] || python3 -m venv Backend/.venv
Backend/.venv/bin/pip install -q -r Backend/requirements.txt

echo "Page…"
# Previews of links to the page need its complete address
VITE_SITE_URL="$(sed -n 's/^SITE_URL=//p' deploy/echo.env)"
export VITE_SITE_URL
# Built next to the old one, which is served until the new one is complete
(cd Frontend && npm ci --silent --no-audit --no-fund && npm run -s build -- --outDir dist.new --emptyOutDir --logLevel warn)
rm -rf Frontend/dist.old
[ ! -d Frontend/dist ] || mv Frontend/dist Frontend/dist.old
mv Frontend/dist.new Frontend/dist
rm -rf Frontend/dist.old

echo "Services…"
mkdir -p "$UNITS"
for unit in echo-redis echo; do
  sed -e "s|@ROOT@|$ROOT|g" -e "s|@REDIS@|$(command -v redis-server)|g" "deploy/systemd/$unit.service" > "$UNITS/$unit.service"
done
systemctl --user daemon-reload
systemctl --user enable --quiet echo-redis echo
systemctl --user start echo-redis
systemctl --user restart echo
# Without this, they would only run while you are logged in
[ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" = yes ] || loginctl enable-linger ||
  echo "Run 'sudo loginctl enable-linger $USER', so that ECHO starts with the computer." >&2

for _ in $(seq 60); do
  if curl -fsS "http://127.0.0.1:$PORT/api/health" 2>/dev/null | grep -q '"redis":true'; then
    echo "ECHO runs on http://127.0.0.1:$PORT, for this computer only. To put it online: deploy/tunnel.sh your.domain"
    exit 0
  fi
  sleep 1
done
echo "ECHO doesn't answer. See: journalctl --user -u echo -n 50" >&2
exit 1
