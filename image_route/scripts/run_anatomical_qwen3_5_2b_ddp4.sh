#!/usr/bin/env bash
# Fast-launch DDP-4 for the "anatomical" 3D VLM arm.
#
# Same DDP-4 recipe as image_route/scripts/run_perceiver_qwen3vl_2b_fast_ddp4.sh:
#   - per_device=8, accum=1, world_size=4 -> eff-batch 32
#   - fused AdamW, NCCL/OMP env tuning
# Only difference vs the Perceiver arm: config = anatomical_qwen3_5_2b.yaml,
# which sets vision_pool_mode="anatomical" and points at the mask-pooled cache.
#
# Prerequisites:
#   1. Anatomical cache built:
#        uv run python -m scripts.extract_anatomical_pooled_embeddings --split train
#        uv run python -m scripts.extract_anatomical_pooled_embeddings --split validation
#      Both must complete before this script fires (checked below).
#   2. All 4 GPUs idle (currently held by the Perceiver DDP-4 run for ~12 h).
#
# Usage:
#   image_route/scripts/run_anatomical_qwen3_5_2b_ddp4.sh 0 1 2 3

set -euo pipefail
REPO="/workspace/code"
CFG="image_route/configs/anatomical_qwen3_5_2b.yaml"
RUN_NAME="anatomical_qwen3_5_2b"
CKPT_DIR="/workspace/checkpoints/${RUN_NAME}"

# ---- args ----
if [ $# -lt 1 ]; then
    echo "Usage: $0 <gpu_A> [gpu_B [gpu_C gpu_D]]" >&2
    echo "  Accepts 1, 2, or 4 GPUs. Eff-batch always 32 for parity with the global arm." >&2
    exit 1
fi
GPUS=("$@")
NGPU=${#GPUS[@]}
CVD=$(IFS=,; echo "${GPUS[*]}")
PER_DEV=8
# Eff-batch held at 32 across configurations to match the global Perceiver arm:
#   NGPU=1: 8 x 1 x 4 = 32 (single-GPU; accum eats the parallelism budget)
#   NGPU=2: 8 x 2 x 2 = 32
#   NGPU=4: 8 x 4 x 1 = 32
case "$NGPU" in
    1) ACCUM=4 ;;
    2) ACCUM=2 ;;
    4) ACCUM=1 ;;
    *) echo "Only NGPU=1, 2, or 4 supported (got $NGPU)." >&2
       exit 1 ;;
esac
SESS="anatomical_qwen3_5_2b_ddp${NGPU}"
FULL_LOG="runs/${RUN_NAME}.log"

# ---- prerequisite check: cache exists? ----
ANATOMICAL_ROOT="/workspace/data/ct_rate_embeddings/anatomical"
for split_dir in "$ANATOMICAL_ROOT/train" "$ANATOMICAL_ROOT/validation"; do
    n=$(find "$split_dir" -maxdepth 1 -name '*.pt' 2>/dev/null | wc -l)
    if [ "$n" -lt 100 ]; then
        echo "[launch] ABORT: $split_dir has only $n .pt files (<100); run" >&2
        echo "         scripts/extract_anatomical_pooled_embeddings.py first." >&2
        exit 2
    fi
    echo "[launch] cache OK: $split_dir ($n .pt files)"
done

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

if [ "$NGPU" -eq 1 ]; then
    # Single-GPU: skip torchrun entirely -- HF Trainer runs directly on the
    # visible GPU without DDP init overhead. Matches the pattern in
    # run_perceiver_qwen3vl_2b.sh's DDP=0 branch.
    tmux new-session -d -s "$SESS" \
        "cd $REPO && $DDP_ENV uv run python \
         -m vlm_rrg.models.vlm_3d.train \
         --config $CFG \
         --run-name $RUN_NAME \
         --output-dir $CKPT_DIR \
         --per-device-batch-size $PER_DEV \
         --gradient-accumulation-steps $ACCUM \
         2>&1 | tee $FULL_LOG"
else
    tmux new-session -d -s "$SESS" \
        "cd $REPO && $DDP_ENV uv run torchrun --nproc_per_node=$NGPU --standalone \
         -m vlm_rrg.models.vlm_3d.train \
         --config $CFG \
         --run-name $RUN_NAME \
         --output-dir $CKPT_DIR \
         --per-device-batch-size $PER_DEV \
         --gradient-accumulation-steps $ACCUM \
         2>&1 | tee $FULL_LOG"
fi

sleep 2
tmux has-session -t "$SESS" || { echo "  tmux session did not start"; exit 3; }

echo ""
echo "=== launched $SESS on GPUs $CVD ==="
echo "  full log : $REPO/$FULL_LOG"
echo "  ckpt dir : $CKPT_DIR"
echo ""
echo "  Watch:  tmux attach -t $SESS       (Ctrl+B D to detach)"
echo "     or:  tail -f $REPO/$FULL_LOG"
echo ""
echo "  Expected s/it (rough, anatomical arm's short seqlen ~687):"
echo "    NGPU=1  ~2-3 s/it (accum=4)  → ~10-14 h total"
echo "    NGPU=2  ~1.5-2 s/it (accum=2) → ~5-7 h total"
echo "    NGPU=4  ~1-1.5 s/it (accum=1) → ~3-5 h total"
