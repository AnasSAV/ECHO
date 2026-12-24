#!/usr/bin/env bash
# Puts ECHO online under an address of a domain that is in your Cloudflare account:
#   deploy/tunnel.sh echo.example.com
set -euo pipefail

ADDRESS="${1:?Give the address, such as echo.example.com}"
TUNNEL="${2:-echo}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNITS="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
export PATH="$HOME/.local/bin:$PATH"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

if ! command -v cloudflared >/dev/null; then
  case "$(uname -m)" in x86_64) kind=amd64 ;; aarch64) kind=arm64 ;; *) echo "Install cloudflared first." >&2; exit 1 ;; esac
  echo "Downloading cloudflared…"
  file="$(mktemp)"
  read -r url digest < <(curl -fsSL https://api.github.com/repos/cloudflare/cloudflared/releases/latest | python3 -Ic "
import json, sys
print(*next((a['browser_download_url'], a['digest']) for a in json.load(sys.stdin)['assets'] if a['name'] == 'cloudflared-linux-$kind'))")
  curl -fsSL "$url" -o "$file"
  echo "${digest#sha256:}  $file" | sha256sum --check --quiet
  mkdir -p "$HOME/.local/bin"
  install -m 755 "$file" "$HOME/.local/bin/cloudflared"
  rm "$file"
fi

# Opens a page of Cloudflare, or shows its address: choose the domain there
[ -f "$HOME/.cloudflared/cert.pem" ] || cloudflared tunnel login

cloudflared tunnel list --name "$TUNNEL" --output json | grep -q '"id"' || cloudflared tunnel create "$TUNNEL"
cloudflared tunnel route dns "$TUNNEL" "$ADDRESS"

mkdir -p "$UNITS"
sed -e "s|@ROOT@|$ROOT|g" -e "s|@CLOUDFLARED@|$(command -v cloudflared)|g" -e "s|@TUNNEL@|$TUNNEL|g" \
  "$ROOT/deploy/systemd/echo-tunnel.service" > "$UNITS/echo-tunnel.service"
systemctl --user daemon-reload
systemctl --user enable --quiet echo-tunnel
systemctl --user restart echo-tunnel

for _ in $(seq 60); do
  if curl -fsS "https://$ADDRESS/api/health" 2>/dev/null | grep -q '"redis":true'; then
    echo "ECHO is online: https://$ADDRESS"
    exit 0
  fi
  sleep 2
done
echo "https://$ADDRESS doesn't answer yet. A new address can take a few minutes. See: journalctl --user -u echo-tunnel -n 50" >&2
exit 1
