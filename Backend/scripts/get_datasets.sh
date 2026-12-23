#!/usr/bin/env bash
# Put the Common Voice, RAVDESS and CREMA-D subsets into Backend/data/, which is gitignored.
# Common Voice and RAVDESS are kept in the repository history (commit 0126cd1), so they are
# restored offline in any full clone. CREMA-D is downloaded (12 MB).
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

python3 "$ROOT/Backend/scripts/get_crema_d.py" ||
  echo "Continuing without CREMA-D; run Backend/scripts/get_crema_d.py to try again" >&2
