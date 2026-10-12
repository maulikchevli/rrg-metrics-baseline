#!/usr/bin/env bash
# Extract COLIPRI patch embeddings for CT-RATE VALIDATION split into
# /workspace/data/ct_rate_embeddings/validation/.
# Runs in background; tails the log until Ctrl+C (extraction keeps running).
#
# Usage:
#   image_route/scripts/run_extract_val_embeddings.sh              # GPU=2, batch=8 (defaults)
#   image_route/scripts/run_extract_val_embeddings.sh 3            # GPU=3, batch=8
#   image_route/scripts/run_extract_val_embeddings.sh 2 4          # GPU=2, batch=4 (safer for OOM)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/env.sh"

GPU="${1:-2}"
BATCH="${2:-8}"
CFG="image_route/configs/stage3_qwen3_5_2b_cached.yaml"
LOG="$REPO_ROOT/runs/extract_val.log"

mkdir -p "$REPO_ROOT/runs"

echo "=== [extract-val] launching on GPU $GPU (batch=$BATCH) ==="
echo "  config : $CFG"
echo "  log    : $LOG"

CUDA_VISIBLE_DEVICES="$GPU" nohup uv run python image_route/scripts/extract_colipri_embeddings.py \
    --config "$CFG" \
    --split validation \
    --batch-size "$BATCH" \
    --gpu 0 \
    > "$LOG" 2>&1 &
PID=$!
echo "  pid    : $PID"

sleep 2
echo ""
echo "=== tailing log (Ctrl+C to stop tailing; extraction keeps running) ==="
tail -f "$LOG"
