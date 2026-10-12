#!/usr/bin/env bash
# Fast-launch DDP-4 for the "anatomical medarc select+merge" 3D VLM arm.
#
# Same DDP-4 recipe as image_route/scripts/run_anatomical_qwen3_5_2b_ddp4.sh:
#   - per_device=8, accum=1, world_size=4 -> eff-batch 32
#   - fused AdamW, NCCL/OMP env tuning
# Only difference vs the K=63 anatomical arm: config selects
# vision_pool_mode="anatomical_medarc_selectmerge" and reads both the
# whole-scan (13824, 768) token cache AND the sidecar (K=63, 13824) fp16
# weights cache instead of the pre-pooled (K=63, 768) anatomical cache.
#
# Prerequisites (both verified below):
#   1. Whole-scan token cache:  /workspace/data/ct_rate_embeddings/{train,validation}
#   2. Weights sidecar cache:   /workspace/data/ct_rate_embeddings/anatomical_weights/{train,validation}
#
# Usage:
#   image_route/scripts/run_anatomical_medarc_selectmerge_ddp4.sh 0 1 2 3
#
# Optional: wait for all four GPUs to be fully idle (util=0%, mem<500MB) before
# firing the run. Useful when queueing behind another training job:
#   WAIT_FOR_GPUS=1 image_route/scripts/run_anatomical_medarc_selectmerge_ddp4.sh 0 1 2 3
# Polls every 60 s. Ctrl-C to abort.

set -euo pipefail
REPO="/workspace/code"
CFG="image_route/configs/anatomical_medarc_selectmerge_qwen3_5_2b.yaml"
RUN_NAME="anatomical_medarc_selectmerge_qwen3_5_2b"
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
# per-device batch dropped from 8 -> 6 after an OOM at bs=8 on DDP-4 (2026-09-18).
# ~670-tokens/scan LLM context (Variant B with digest ON) + 24k trainable proj
# params + LoRA + full autograd graph fills the H100 above bs=6/rank.
# Eff-batch = 6 * NGPU * ACCUM held at 24 across configurations.
PER_DEV=6
case "$NGPU" in
    1) ACCUM=4 ;;    # 6 * 1 * 4 = 24
    2) ACCUM=2 ;;    # 6 * 2 * 2 = 24
    4) ACCUM=1 ;;    # 6 * 4 * 1 = 24
    *) echo "Only NGPU=1, 2, or 4 supported (got $NGPU)." >&2
       exit 1 ;;
esac
SESS="anatomical_medarc_sm_ddp${NGPU}"
FULL_LOG="runs/${RUN_NAME}.log"

# ---- prerequisite check: BOTH caches exist ----
WHOLESCAN_ROOT="/workspace/data/ct_rate_embeddings"
WEIGHTS_ROOT="/workspace/data/ct_rate_embeddings/anatomical_weights"
for split in train validation; do
    for label in "whole-scan:$WHOLESCAN_ROOT/$split" "weights:$WEIGHTS_ROOT/$split"; do
        name="${label%%:*}"; dir="${label##*:}"
        n=$(find "$dir" -maxdepth 1 -name '*.pt' 2>/dev/null | wc -l)
        if [ "$n" -lt 100 ]; then
            echo "[launch] ABORT: $name cache at $dir has only $n .pt files (<100)." >&2
            if [ "$name" = "weights" ]; then
                echo "         Run: uv run python image_route/scripts/extract_anatomical_token_labels.py --split $split --workers 32" >&2
            fi
            exit 2
        fi
        echo "[launch] cache OK ($name/$split): $n .pt files"
    done
done

# ---- silent-drift check: warn if weights cache is older than whole-scan cache ----
WS_MTIME=$(stat -c %Y "$WHOLESCAN_ROOT/train" 2>/dev/null || echo 0)
W_MTIME=$(stat -c %Y  "$WEIGHTS_ROOT/train"   2>/dev/null || echo 0)
if [ "$W_MTIME" -lt "$WS_MTIME" ]; then
    echo "[launch] WARN: weights cache is OLDER than whole-scan cache." >&2
    echo "         If the whole-scan cache was rebuilt with different preprocessing" >&2
    echo "         (image_size, spacing, patch grid), rebuild the sidecar." >&2
fi

# ---- optional: wait for GPUs to be fully idle before firing ----
if [ "${WAIT_FOR_GPUS:-0}" = "1" ]; then
    echo "[launch] WAIT_FOR_GPUS=1 -> polling GPUs $CVD until idle (util=0%, mem<500 MB)"
    while true; do
        ready=1
        for g in "${GPUS[@]}"; do
            # nvidia-smi returns "<util>, <mem_used_MiB>" -- both must be low.
            read -r util mem < <(nvidia-smi --id="$g" \
                --query-gpu=utilization.gpu,memory.used \
                --format=csv,noheader,nounits | tr -d ',')
            util=${util:-100}; mem=${mem:-99999}
            if [ "$util" -gt 5 ] || [ "$mem" -gt 500 ]; then
                ready=0
                echo "[launch]   gpu $g busy: util=${util}% mem=${mem} MiB"
                break
            fi
        done
        if [ "$ready" = "1" ]; then
            echo "[launch] all GPUs idle -> firing"
            break
        fi
        sleep 60
    done
fi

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
echo "  Expected s/it (rough; variable per batch, ~670 vision tokens/scan at defaults):"
echo "    NGPU=1  ~5-8 s/it (bs=6 accum=4)"
echo "    NGPU=2  ~3-5 s/it (bs=6 accum=2)"
echo "    NGPU=4  ~2-3 s/it (bs=6 accum=1) -> ~10-15 h total (eff-batch=24)"
