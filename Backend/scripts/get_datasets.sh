#!/usr/bin/env bash
# Restore the bundled Common Voice and RAVDESS subsets into Backend/data/.
# Backend/data/ is gitignored, but the subsets are kept in the repository history
# (commit 0126cd1), so this works offline in any full clone.
set -euo pipefail

DATA_COMMIT=0126cd152fe77d19ab3b62846215abeeede74188
ROOT="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"

if ! git -C "$ROOT" cat-file -e "${DATA_COMMIT}^{commit}" 2>/dev/null; then
  echo "Dataset commit not found locally; fetching full history..."
  git -C "$ROOT" fetch --unshallow origin 2>/dev/null || git -C "$ROOT" fetch origin
fi

git -C "$ROOT" archive "$DATA_COMMIT" Backend/data | tar -x -C "$ROOT"

cv=$(find "$ROOT/Backend/data/common_voice_valid_dev" -name '*.mp3' | wc -l)
rv=$(find "$ROOT/Backend/data/ravdess_subset" -name '*.wav' | wc -l)
echo "Restored Backend/data: ${cv} Common Voice clips, ${rv} RAVDESS clips"
