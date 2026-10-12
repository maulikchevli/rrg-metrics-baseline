#!/usr/bin/env bash
# Sequential driver for the v3-lesion training-sample scaling ablation.
# Runs N=736, 2884, 6000 one after another on the SAME 4 GPUs.
#
# Each training is launched via image_route/scripts/run_anatomical_medarc_selectmerge_v3_lesion_scaleN_ddp4.sh
# (detached in its own tmux session). The driver blocks until each tmux
# session exits, then launches the next.
#
# Usage:
#   image_route/scripts/run_v3_lesion_scaleN_sequential_ddp4.sh <gpu_A> <gpu_B> <gpu_C> <gpu_D>
#
# Example (4 H100 NVL at indices 0-3):
#   nohup image_route/scripts/run_v3_lesion_scaleN_sequential_ddp4.sh 0 1 2 3 \
#       > runs/v3_lesion_scaleN_sequential.master.log 2>&1 &
#   tail -f runs/v3_lesion_scaleN_sequential.master.log
#
# Expected total wall-clock (4 H100 NVL, eff-batch 24, epochs 16):
#   N= 736: ~25 min
#   N=2884: ~1.5 h
#   N=6000: ~3 h
#   TOTAL:  ~4.5-5 h  (dominated by N=6000)
#
# Resume semantics: each run's inner launcher auto-detects whether a
# checkpoint-* already exists under its own output_dir. If so, it passes
# --resume-from-checkpoint to HF Trainer, which continues from the latest
# saved state. If no checkpoint, it starts fresh. To force a fresh run even
# with existing checkpoints:
#   FORCE_FRESH=1 bash image_route/scripts/run_v3_lesion_scaleN_sequential_ddp4.sh ...
# (this does NOT delete checkpoints — just suppresses auto-resume so training
# runs the full schedule from step 0 and will overwrite in-flight ckpts).

set -euo pipefail
REPO="/workspace/code"

if [ $# -lt 4 ]; then
    echo "Usage: $0 <gpu_A> <gpu_B> <gpu_C> <gpu_D>" >&2
    echo "  Requires exactly 4 GPUs (driver assumes DDP-4 per training run)." >&2
    exit 1
fi
GPU_A="$1"; GPU_B="$2"; GPU_C="$3"; GPU_D="$4"

cd "$REPO"
mkdir -p runs

run_one() {
    local N="$1"
    local TIMEOUT_H="$2"   # kill-after wall-clock cap, in hours (safety against NCCL deadlocks)
    local SESS="v3_lesion_scaleN${N}_ddp4"
    local RUN_NAME="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN${N}"
    local LOG="runs/${RUN_NAME}.log"

    echo ""
    echo "============================================================"
    echo "[sequential] launching N=$N on GPUs $GPU_A,$GPU_B,$GPU_C,$GPU_D"
    echo "[sequential] start time: $(date -Iseconds)  timeout: ${TIMEOUT_H}h"
    echo "============================================================"

    # Kill any stale session (shouldn't exist, but be defensive)
    tmux kill-session -t "$SESS" 2>/dev/null || true

    # Launch the detached DDP-4 training session
    bash image_route/scripts/run_anatomical_medarc_selectmerge_v3_lesion_scaleN_ddp4.sh \
        "$N" "$GPU_A" "$GPU_B" "$GPU_C" "$GPU_D"

    # Wait for the tmux session to exit (training done). Enforce a wall-clock
    # cap so a hung NCCL / stuck dataloader can't stall the whole sequence.
    echo "[sequential] waiting for tmux session $SESS to exit (max ${TIMEOUT_H}h)..."
    local start_ts=$SECONDS
    local max_s=$(( TIMEOUT_H * 3600 ))
    while tmux has-session -t "$SESS" 2>/dev/null; do
        if [ $(( SECONDS - start_ts )) -gt $max_s ]; then
            echo "[sequential] TIMEOUT after ${TIMEOUT_H}h — killing session $SESS and aborting."
            tmux kill-session -t "$SESS" 2>/dev/null || true
            exit 11
        fi
        sleep 60
    done
    echo "[sequential] N=$N finished at $(date -Iseconds) (elapsed $(( (SECONDS - start_ts) / 60 )) min)"
    echo "[sequential] log tail:"
    tail -n 20 "$LOG" 2>/dev/null || true

    # Sanity: did at least one checkpoint land?
    local CKPT_DIR="/workspace/checkpoints/${RUN_NAME}"
    if ! ls -d "${CKPT_DIR}"/checkpoint-* >/dev/null 2>&1; then
        echo "[sequential] WARN: no checkpoint-* dirs under ${CKPT_DIR} after N=$N."
        echo "[sequential] Aborting rest of the sequence (something went wrong)."
        exit 10
    fi
    echo "[sequential] ok -- found checkpoints under ${CKPT_DIR}"
}

# Wall-clock caps per N (hours). Set generously (~2x the expected runtime).
run_one   736  1    # expected ~25 min, cap 1h
run_one  2884  4    # expected ~1.5h, cap 4h
run_one  6000  7    # expected ~3h, cap 7h

echo ""
echo "============================================================"
echo "[sequential] all three runs completed."
echo "[sequential] finish time: $(date -Iseconds)"
echo "[sequential] ckpts under /workspace/checkpoints/anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN{736,2884,6000}/"
echo "============================================================"
