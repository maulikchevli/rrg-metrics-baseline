#!/usr/bin/env bash
# Fast-launch DDP-4 Perceiver run using the anatomical arm's exact train/dev split.
#
# Usage:
#   image_route/scripts/run_perceiver_qwen3vl_2b_fast_ddp4_anatomical_split.sh 0 1 2 3

set -euo pipefail
REPO="/workspace/code"
CFG="image_route/configs/perceiver_qwen3vl_2b_anatomical_split.yaml"
RUN_NAME="perceiver_qwen3vl_2b_anatomical_split_ddp4"
CKPT_DIR="/workspace/checkpoints/${RUN_NAME}"

if [ $# -lt 4 ]; then
    echo "Usage: $0 <gpu_A> <gpu_B> <gpu_C> <gpu_D>" >&2
    echo "  Requires exactly 4 GPUs." >&2
    exit 1
fi

GPUS=("$@")
NGPU=${#GPUS[@]}
CVD=$(IFS=,; echo "${GPUS[*]}")
PER_DEV=8
ACCUM=1                                    # 8 * 4 * 1 = 32 effective batch
SESS="perc_qwen3vl_anatomical_ddp4"
FULL_LOG="runs/${RUN_NAME}.log"

echo "[launch] NGPU=$NGPU CVD=$CVD per_device=$PER_DEV accum=$ACCUM eff_batch=$(( PER_DEV * NGPU * ACCUM ))"
echo "[launch] config=$CFG"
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
