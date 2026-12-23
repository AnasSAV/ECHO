#!/usr/bin/env bash
# Start Redis, the FastAPI backend (port 8000) and the Vite frontend (port 8080).
# Ctrl+C stops everything this script started.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.local/node/bin:$HOME/.local/bin:$PATH"

pids=()
cleanup() { echo; echo "Stopping..."; kill "${pids[@]}" 2>/dev/null || true; wait 2>/dev/null || true; }
trap cleanup EXIT INT TERM

# 1. Redis: reuse one already listening on 6379, else Docker, else a local redis-server.
if (exec 3<>/dev/tcp/127.0.0.1/6379) 2>/dev/null; then
  echo "[redis] already running on :6379"
elif docker info >/dev/null 2>&1; then
  echo "[redis] starting via docker compose"
  (cd "$ROOT/Backend" && docker compose up -d)
elif command -v redis-server >/dev/null; then
  echo "[redis] starting local redis-server"
  redis-server --port 6379 --save "" --appendonly no \
    --maxmemory 256mb --maxmemory-policy allkeys-lru >/dev/null &
  pids+=($!)
else
  echo "No Redis found: install Docker access or redis-server." >&2; exit 1
fi

# 2. Backend (must run from Backend/: upload paths are relative)
echo "[backend] http://localhost:8000  (docs: /docs)"
(cd "$ROOT/Backend" && exec .venv/bin/uvicorn app.main:app --reload --host 0.0.0.0 --port 8000) &
pids+=($!)

# 3. Frontend
echo "[frontend] http://localhost:8080"
(cd "$ROOT/Frontend" && exec npm run dev) &
pids+=($!)

wait -n
