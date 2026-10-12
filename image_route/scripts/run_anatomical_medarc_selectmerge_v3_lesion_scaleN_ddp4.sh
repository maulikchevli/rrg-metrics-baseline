#!/usr/bin/env bash
# DDP-launcher for a single training-sample-scaling point of the v3 lesion
# ablation. Mirrors the full-data image_route/scripts/run_anatomical_medarc_selectmerge_v3_lesion_ddp4.sh;
# the only difference is config selection by N.
#
# Usage:
#   image_route/scripts/run_anatomical_medarc_selectmerge_v3_lesion_scaleN_ddp4.sh N <gpu_A> [gpu_B [gpu_C gpu_D]]
#
# Example (4 H100 NVL at indices 0-3, N=736):
#   image_route/scripts/run_anatomical_medarc_selectmerge_v3_lesion_scaleN_ddp4.sh 736 0 1 2 3
#
# WAIT_FOR_GPUS=1 polls until the chosen GPUs are idle before firing.

set -euo pipefail
REPO="/workspace/code"

if [ $# -lt 2 ]; then
    echo "Usage: $0 <N> <gpu_A> [gpu_B [gpu_C gpu_D]]" >&2
    echo "  N must be one of: 736 2884 6000 12000." >&2
    exit 1
fi

N="$1"; shift
case "$N" in
    736|2884|6000|12000) ;;
    *) echo "N must be one of 736 2884 6000 12000 (got $N)." >&2; exit 1 ;;
esac
CFG="image_route/configs/anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN${N}.yaml"
RUN_NAME="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN${N}"
CKPT_DIR="/workspace/checkpoints/${RUN_NAME}"

# ---- GPUs ----
GPUS=("$@")
NGPU=${#GPUS[@]}
CVD=$(IFS=,; echo "${GPUS[*]}")
PER_DEV=3
case "$NGPU" in
    1) ACCUM=8 ;;
    2) ACCUM=4 ;;
    4) ACCUM=2 ;;
    *) echo "Only NGPU=1, 2, or 4 supported (got $NGPU)." >&2; exit 1 ;;
esac
SESS="v3_lesion_scaleN${N}_ddp${NGPU}"
FULL_LOG="runs/${RUN_NAME}.log"

# ---- prerequisite check: BOTH caches exist ----
WHOLESCAN_ROOT="/workspace/data/ct_rate_embeddings"
WEIGHTS_ROOT="/workspace/data/ct_rate_embeddings/anatomical_weights_v3"
for split in train validation; do
    for label in "whole-scan:$WHOLESCAN_ROOT/$split" "weights:$WEIGHTS_ROOT/$split"; do
        name="${label%%:*}"; dir="${label##*:}"
        n=$(find "$dir" -maxdepth 1 -name '*.pt' 2>/dev/null | wc -l)
        if [ "$n" -lt 100 ]; then
            echo "[launch] ABORT: $name cache at $dir has only $n .pt files (<100)." >&2
            exit 2
        fi
        echo "[launch] cache OK ($name/$split): $n .pt files"
    done
done

# ---- optional: wait for GPUs to be fully idle before firing ----
if [ "${WAIT_FOR_GPUS:-0}" = "1" ]; then
    echo "[launch] WAIT_FOR_GPUS=1 -> polling GPUs $CVD until idle (util=0%, mem<500 MB)"
    while true; do
        ready=1
        for g in "${GPUS[@]}"; do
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

echo "[launch] N=$N NGPU=$NGPU CVD=$CVD per_device=$PER_DEV accum=$ACCUM eff_batch=$(( PER_DEV * NGPU * ACCUM ))"
echo "[launch] ckpt_dir=$CKPT_DIR log=$FULL_LOG session=$SESS"

cd "$REPO"
mkdir -p runs
tmux kill-session -t "$SESS" 2>/dev/null || true

# Resume logic: if the output dir already has at least one checkpoint-*, pass
# --resume-from-checkpoint so HF Trainer picks up where it left off. Overridable
# with FORCE_FRESH=1 (wipe nothing but force a fresh schedule from step 0).
RESUME_FLAG=""
if [ "${FORCE_FRESH:-0}" != "1" ] && ls -d "$CKPT_DIR"/checkpoint-* >/dev/null 2>&1; then
    RESUME_FLAG="--resume-from-checkpoint"
    LATEST_CKPT=$(ls -dt "$CKPT_DIR"/checkpoint-* | head -1)
    echo "[launch] resume detected: will auto-pick latest checkpoint under $CKPT_DIR"
    echo "[launch]   (most recent: $(basename "$LATEST_CKPT"))"
else
    echo "[launch] no prior checkpoint-* under $CKPT_DIR -> fresh training."
fi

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
         $RESUME_FLAG \
         2>&1 | tee -a $FULL_LOG"
else
    tmux new-session -d -s "$SESS" \
        "cd $REPO && $DDP_ENV uv run torchrun --nproc_per_node=$NGPU --standalone \
         -m vlm_rrg.models.vlm_3d.train \
         --config $CFG \
         --run-name $RUN_NAME \
         --output-dir $CKPT_DIR \
         --per-device-batch-size $PER_DEV \
         --gradient-accumulation-steps $ACCUM \
         $RESUME_FLAG \
         2>&1 | tee -a $FULL_LOG"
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
