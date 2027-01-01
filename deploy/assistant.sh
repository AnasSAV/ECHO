#!/usr/bin/env bash
# The language model behind ECHO's assistant, run by llama.cpp on this computer only:
#
#   deploy/assistant.sh get    downloads both (7 GB) to ~/echo-assistant, or $ASSISTANT_DIR
#   deploy/assistant.sh run    starts it on http://127.0.0.1:8091, or the port in $ASSISTANT_URL
#
# Then set ASSISTANT_URL=http://127.0.0.1:8091 for ECHO. Needs about 8 GB of memory on an NVIDIA GPU.
# Versions are fixed, and everything is checked against its fingerprint.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIR="${ASSISTANT_DIR:-$HOME/echo-assistant}"
PORT="${ASSISTANT_URL:-http://127.0.0.1:8091}"
PORT="${PORT%/}"
PORT="${PORT##*:}"
# Questions answered at the same time, and the room each of them has. More need more memory
AT_ONCE="${ASSISTANT_AT_ONCE:-2}"
TOKENS=32768

MODEL=Qwen3.5-9B-UD-Q4_K_XL.gguf
MODELS_FROM=https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5
LLAMA=b13813
LLAMA_FROM=https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA

fetch() {  # address, file, SHA-256
  [ -f "$2" ] && return
  echo "$(basename "$2")…"
  curl -fL --progress-bar -C - -o "$2.part" "$1"
  echo "$3  $2.part" | sha256sum -c --quiet || { rm -f "$2.part"; echo "$1 isn't what was expected." >&2; exit 1; }
  mv "$2.part" "$2"
}

unpack() {  # name of the release's file, folder, SHA-256
  [ -d "$DIR/$2" ] && return
  fetch "$LLAMA_FROM/$1" "$DIR/$2.tar.gz" "$3"
  mkdir -p "$DIR/$2.part"
  tar xzf "$DIR/$2.tar.gz" -C "$DIR/$2.part" --strip-components=1 --no-same-owner
  mv "$DIR/$2.part" "$DIR/$2"
  rm "$DIR/$2.tar.gz"
}

get() {
  [ "$(uname -sm)" = "Linux aarch64" ] || {
    echo "This gets the build for 64-bit ARM. For other computers, take llama.cpp from https://github.com/ggml-org/llama.cpp/releases" >&2; exit 1; }
  mkdir -p "$DIR/models"
  unpack "llama-$LLAMA-bin-ubuntu-cuda-13.5-arm64.tar.gz" "llama-$LLAMA" 365d6b4fbb5727446754e875a15a53902fa5ad47f5b2d2dcb5284d2d8f7830b2
  unpack "cudart-llama-$LLAMA-bin-ubuntu-cuda-13.5-arm64.tar.gz" "cuda-$LLAMA" 9d3e6eae63a013df810bf4cb37e90b643347a5089efa0e46dfd379556fc0fa89
  fetch "$MODELS_FROM/$MODEL" "$DIR/models/$MODEL" 6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293
  echo "Everything is in $DIR ($(du -sh "$DIR" | cut -f1))."
}

run() {
  [ -f "$DIR/models/$MODEL" ] || { echo "Run '$0 get' first." >&2; exit 1; }
  export LD_LIBRARY_PATH="$DIR/cuda-$LLAMA"
  mkdir -p "$DIR/cache"
  export HOME="$DIR/cache" CUDA_CACHE_PATH="$DIR/cache/cuda" TMPDIR="$DIR/cache"
  # Shut in with its own files and no connections, as it reads questions from strangers.
  # No page of its own, and nothing about the questions in the log
  exec python3 "$ROOT/deploy/sandbox.py" \
    --read /usr --read /bin --read /lib --read /lib64 --read /etc --read /sys --read /run/nvidia-persistenced \
    --write /dev --write /proc --read "$(readlink -f "$DIR")" --write "$(readlink -f "$DIR/cache")" --bind "$PORT" -- \
    "$DIR/llama-$LLAMA/llama-server" --offline --no-ui --no-slots --log-verbosity 1 \
    --host 127.0.0.1 --port "$PORT" --model "$DIR/models/$MODEL" --jinja \
    --n-gpu-layers all --parallel "$AT_ONCE" --ctx-size $((AT_ONCE * TOKENS)) --no-kv-unified --cache-ram 1024
}

case "${1:-}" in
  get) get ;;
  run) run ;;
  *) sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 1 ;;
esac
