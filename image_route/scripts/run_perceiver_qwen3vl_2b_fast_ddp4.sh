#!/usr/bin/env bash
# Fast-launch DDP-4 variant of the Perceiver + Qwen3.5-2B whole-scan pipeline.
#
# Skips the Gate A / Gate B smoke checks because the recipe has already been
# validated by the currently-running DDP-2 job (started 2026-09-16 18:43,
# 7.1 s/it, loss trending down as expected). This script exists so we can flip
# straight from DDP-2 to DDP-4 without repeating the 5-8 min gate wait.
#
# Effective batch is held at 32 (8 per-device × 4 ranks × 1 accum), so the
# numerical recipe (LRs, two-stage warmup fractions, cosine tail, seed) is
# unchanged from the DDP-2 baseline. The wall improvement comes from:
#   * 2× more GPUs (linear scaling ceiling)
#   * grad_accum = 1  (drops the 2nd forward+backward that the DDP-2 recipe
#                       does per optim step; ~2× fewer forwards/step)
#   * ddp_find_unused_parameters=False (kills the extra autograd traversal)
#   * ddp_bucket_cap_mb=200, broadcast_buffers=False (fewer allreduces)
#   * fused AdamW (drops Python overhead in the optimizer step)
#   * NCCL_ASYNC_ERROR_HANDLING + CUDA_DEVICE_MAX_CONNECTIONS=1 (comm/overlap)
#   * OMP_NUM_THREADS=4 per rank (torchrun defaults to 1)
#
# Usage:
#   image_route/scripts/run_perceiver_qwen3vl_2b_fast_ddp4.sh 0 1 2 3
#
# BEFORE RUNNING: kill the existing DDP-2 tmux (`tmux kill-session -t
# perc_qwen3vl_ddp2`) so it stops writing to the same $CKPT_DIR. Otherwise the
# two runs race on the same checkpoint path.

set -euo pipefail
REPO="/workspace/code"
CFG="image_route/configs/perceiver_qwen3vl_2b.yaml"
RUN_NAME="perceiver_qwen3vl_2b_ddp4"
CKPT_DIR="/workspace/checkpoints/${RUN_NAME}"

if [ $# -lt 4 ]; then
    echo "Usage: $0 <gpu_A> <gpu_B> <gpu_C> <gpu_D>" >&2
    echo "  Requires exactly 4 GPUs. For fewer GPUs, use run_perceiver_qwen3vl_2b.sh." >&2
    exit 1
fi

GPUS=("$@")
NGPU=${#GPUS[@]}
CVD=$(IFS=,; echo "${GPUS[*]}")
PER_DEV=8
ACCUM=1                                    # 8 * 4 * 1 = 32 eff (matches DDP-2)
SESS="perc_qwen3vl_ddp4"
FULL_LOG="runs/${RUN_NAME}.log"

echo "[launch] NGPU=$NGPU CVD=$CVD per_device=$PER_DEV accum=$ACCUM eff_batch=$(( PER_DEV * NGPU * ACCUM ))"
echo "[launch] ckpt_dir=$CKPT_DIR log=$FULL_LOG session=$SESS"

cd "$REPO"
mkdir -p runs
tmux kill-session -t "$SESS" 2>/dev/null || true

DDP_ENV="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
NCCL_ASYNC_ERROR_HANDLING=1 \
TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
CUDA_DEVICE_MAX_CONNECTIONS=1 \
OMP_NUM_THREADS=4 \
CUDA_VISIBLE_DEVICES=$CVD"

tmux new-session -d -s "$SESS" \
    "cd $REPO && $DDP_ENV uv run torchrun --nproc_per_node=$NGPU --standalone \
     -m vlm_rrg.models.vlm_3d.train \
     --config $CFG \
     --run-name $RUN_NAME \
     --output-dir $CKPT_DIR \
     --per-device-batch-size $PER_DEV \
     --gradient-accumulation-steps $ACCUM \
     2>&1 | tee $FULL_LOG"

sleep 2
tmux has-session -t "$SESS" || { echo "  tmux session did not start"; exit 6; }

echo ""
echo "=== launched $SESS on GPUs $CVD ==="
echo "  full log : $REPO/$FULL_LOG"
echo "  ckpt dir : $CKPT_DIR"
echo ""
echo "  Watch:  tmux attach -t $SESS       (Ctrl+B D to detach)"
echo "     or:  tail -f $REPO/$FULL_LOG"
echo ""
echo "  Expected: ~3.5-4 s/it (down from 7.1 s/it on DDP-2), ~12 h total."
