#!/usr/bin/env bash
# One-time offline preprocessing of CT-RATE TRAIN volumes -> (1, 160, 160, 160) .pt caches.
# Val is preprocessed on-the-fly at eval time (config's preprocess_cache_val = null).
#
# Storage: ~16 MB per fp32 160^3 tensor. Dedupped CT-RATE train has ~24k unique scans;
# a 5000-scan subset is ~80 GB. Full train is ~380 GB.
#
# Usage:
#   image_route/scripts/preprocess_ctrate.sh 16                        # 16 workers, whole train
#   image_route/scripts/preprocess_ctrate.sh 16 train                  # explicit split
#   image_route/scripts/preprocess_ctrate.sh 16 validation             # if you want val on-disk too
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/env.sh"

WORKERS="${1:-8}"
SPLIT="${2:-train}"

CT_RATE=/workspace/data/ct_rate
CACHE=/workspace/data/ct_rate/_colipri_cache

IN="$CT_RATE/$SPLIT"
OUT="$CACHE/$SPLIT"
mkdir -p "$OUT"
echo "=== preprocess $SPLIT at 160^3 ($IN -> $OUT) ==="
# --skip-existing: safe re-run. But note if OUT already has 192^3 tensors from a
# prior run, the CTRateDataset shape-check will invalidate them at load time
# (recompute + overwrite). Or just wipe manually first.
uv run colipri-preprocess batch \
    "$IN" "$OUT" \
    --glob '**/*.nii.gz' \
    --workers "$WORKERS" \
    --save-tensor \
    --input-size 160

echo "[done] cached 160^3 tensors under $OUT"
