#!/usr/bin/env bash
# =============================================================================
# CPU-ONLY: split VISTA multilabels ALREADY produced by a crashed/killed run into
# per-organ masks, so that GPU work isn't thrown away on relaunch. Point it at the
# stage tree of the dead run (e.g. /workspace/data/cache/vista_stage/p6). Writes masks to
# each study's mask_dir (/workspace/data/ct_rate/masks/...). No GPU used.
#
#   bash scripts/run_vista_split.sh /workspace/data/cache/vista_stage/p6      # split the p6 tree
#   WORKERS=64 bash scripts/run_vista_split.sh /workspace/data/cache/vista_stage/p6
#
# After this, relaunch WITHOUT NOSKIP (default skip) and it will skip these studies
# (they now have masks) instead of recomputing them.
# =============================================================================
set -uo pipefail
STAGE_BASE="${1:-/workspace/data/cache/vista_stage/p6}"

REPO="/workspace/code"
MB="${REPO}/shared/segmentation_toolbox"
MANIFEST="${MANIFEST:-${REPO}/text_route/report_writer/data/cohorts/full_train_seg_manifest.csv}"
VPY="${VISTA_VENV:-/workspace/.venvs/vista}/bin/python"
WORKERS="${WORKERS:-48}"

# caches -> /workspace/data/cache (never root)
CACHE_BASE="${CACHE_BASE:-/workspace/data/cache/measure_cache}"
export MPLCONFIGDIR="${CACHE_BASE}/.mplcache" TMPDIR="${CACHE_BASE}/.tmp"
mkdir -p "$MPLCONFIGDIR" "$TMPDIR" 2>/dev/null || true

[[ -x "$VPY" ]]        || { echo "REFUSING: venv missing: $VPY"; exit 1; }
[[ -f "$MANIFEST" ]]   || { echo "REFUSING: manifest missing: $MANIFEST"; exit 1; }
[[ -d "$STAGE_BASE" ]] || { echo "REFUSING: stage base missing: $STAGE_BASE"; exit 1; }

echo "[vista-split] splitting multilabels under $STAGE_BASE -> masks ($WORKERS CPU workers)"
cd "$MB"
exec "$VPY" run_vista_seg.py --split-only \
  --manifest "$MANIFEST" --stage-base "$STAGE_BASE" --split-workers "$WORKERS"
