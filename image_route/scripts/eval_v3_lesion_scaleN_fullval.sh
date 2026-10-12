#!/usr/bin/env bash
# Full CT-RATE val eval for a single training-sample-scaling point of the v3
# lesion ablation. Clone of image_route/scripts/eval_anatomical_medarc_selectmerge_v3_lesion_fullval.sh
# but parameterised by N.
#
# Usage (detached):
#   nohup image_route/scripts/eval_v3_lesion_scaleN_fullval.sh <N> \
#       > runs/eval_anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN<N>_fullval.master.log 2>&1 &
#
# Example:
#   nohup image_route/scripts/eval_v3_lesion_scaleN_fullval.sh 6000 \
#       > runs/eval_v3_lesion_scaleN6000.master.log 2>&1 &
#
# Env overrides:
#   GPU=3            force a GPU index (default: auto-pick first with <5 GB used)
#   BATCH_SIZE=16    generation batch size (default 8)
#   MAX_NEW=384      max new tokens (default 512)
#   NO_WAIT=1        skip the wait loop (training already finished)

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/env.sh"

if [ $# -lt 1 ]; then
    echo "Usage: $0 <N>  where N in {736, 2884, 6000, 12000}" >&2
    exit 1
fi
N="$1"; shift
case "$N" in
    736|2884|6000|12000) ;;
    *) echo "N must be one of 736 2884 6000 12000 (got $N)." >&2; exit 1 ;;
esac

RUN_NAME="anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN${N}"
CFG="image_route/configs/anatomical_medarc_selectmerge_qwen3_5_2b_v3_lesion_scaleN${N}_eval.yaml"
CKPT_ROOT="/workspace/checkpoints/${RUN_NAME}"
RUN_TAG="$RUN_NAME"
OUT_JSONL="runs/eval_${RUN_TAG}_fullval.jsonl"
METRICS_JSON="runs/eval_${RUN_TAG}_fullval_metrics.json"
MEAS_JSON="runs/eval_${RUN_TAG}_fullval_measurement_metrics.json"
LOG="runs/eval_${RUN_TAG}_fullval.log"
RADBERT_WEIGHTS="/workspace/checkpoints/RadBertClassifier.pth"
GT_LABELS_CSV="/workspace/data/ct_rate/reports/valid_predicted_labels.csv"

BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_NEW="${MAX_NEW:-512}"
TRAIN_LOG="${TRAIN_LOG:-runs/${RUN_NAME}.log}"
IDLE_SECS="${IDLE_SECS:-180}"
POLL="${POLL:-30}"

mkdir -p runs
step() { echo ""; echo "=== [eval N=$N] $(date '+%F %T') $* ==="; }

# ---------- 0. wait for training to finish ----------
if [ "${NO_WAIT:-0}" = "1" ]; then
    step "0. NO_WAIT=1 -> skipping wait for training"
elif [ ! -f "$TRAIN_LOG" ]; then
    step "0. training log '$TRAIN_LOG' not found -> assuming training already done"
else
    step "0. waiting for training to finish (watching $TRAIN_LOG; idle >= ${IDLE_SECS}s means exited)"
    LAST=$(stat -c %Y "$TRAIN_LOG")
    STABLE=0
    while :; do
        sleep "$POLL"
        NOW_MT=$(stat -c %Y "$TRAIN_LOG")
        if [ "$NOW_MT" -eq "$LAST" ]; then
            STABLE=$((STABLE + POLL))
            echo "  [$(date '+%T')] train log idle ${STABLE}s / ${IDLE_SECS}s"
            [ "$STABLE" -ge "$IDLE_SECS" ] && { echo "  idle -> training exited."; break; }
        else
            LAST="$NOW_MT"; STABLE=0
            echo "  [$(date '+%T')] still training"
        fi
    done
    sleep 15
fi

# ---------- 1. select checkpoint ----------
step "1. select checkpoint under $CKPT_ROOT"
NEWEST_SUB=$(ls -d "$CKPT_ROOT"/checkpoint-* 2>/dev/null | sort -t- -k2 -n | tail -1 || true)
SUB_MT=0
[ -n "$NEWEST_SUB" ] && [ -f "$NEWEST_SUB/projector.pt" ] && SUB_MT=$(stat -c %Y "$NEWEST_SUB/projector.pt")
CKPT_DIR=""
if [ -d "$CKPT_ROOT/adapter" ] && [ -f "$CKPT_ROOT/projector.pt" ]; then
    TOP_MT=$(stat -c %Y "$CKPT_ROOT/projector.pt")
    [ "$TOP_MT" -ge "$SUB_MT" ] && CKPT_DIR="$CKPT_ROOT"
fi
[ -z "$CKPT_DIR" ] && CKPT_DIR="$NEWEST_SUB"
[ -d "$CKPT_DIR/adapter" ] && [ -f "$CKPT_DIR/projector.pt" ] \
    || { echo "  ERROR: $CKPT_DIR missing adapter/ or projector.pt" >&2; exit 1; }
echo "  using: $CKPT_DIR"

# ---------- 2. pick GPU ----------
step "2. GPU selection"
pick_gpu() {
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F, '$2 < 5000 { gsub(/ /,""); print $1; exit }'
}
if [ -n "${GPU:-}" ]; then
    echo "  using specified GPU=$GPU"
else
    GPU=""
    for attempt in 1 2 3 4 5 6; do
        GPU=$(pick_gpu || true); [ -n "$GPU" ] && break
        echo "  no free GPU (attempt $attempt) -- waiting..."; sleep 20
    done
    [ -n "$GPU" ] || { echo "  ERROR: no free GPU" >&2; exit 2; }
    echo "  auto-selected GPU=$GPU"
fi

# ---------- 3. batched inference ----------
step "3. batched generation on full CT-RATE val (batch=$BATCH_SIZE, max_new=$MAX_NEW)"
CUDA_VISIBLE_DEVICES="$GPU" uv run python -m vlm_rrg.models.vlm_3d.infer \
    --config "$CFG" --checkpoint "$CKPT_DIR" --output "$OUT_JSONL" \
    --n 999999 --split validation \
    --max-new-tokens "$MAX_NEW" --batch-size "$BATCH_SIZE" \
    2>&1 | tee "$LOG"
echo "  predictions written: $(wc -l < "$OUT_JSONL") rows -> $OUT_JSONL"

# ---------- 4. report metrics ----------
step "4. report metrics: BLEU + Rouge-L + RadBERT (point)"
RADBERT_FLAGS=""
[ -f "$RADBERT_WEIGHTS" ] && [ -f "$GT_LABELS_CSV" ] && \
    RADBERT_FLAGS="--radbert --radbert-weights $RADBERT_WEIGHTS --gt-labels-csv $GT_LABELS_CSV"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="$GPU" uv run python -m vlm_rrg.eval.report_metrics \
    "$OUT_JSONL" --clinical $RADBERT_FLAGS -o "$METRICS_JSON" 2>&1 | tee -a "$LOG"

# ---------- 5. measurement-first metrics ----------
step "5. measurement metrics"
uv run python -m vlm_rrg.eval.measurement_metrics \
    --predictions "$OUT_JSONL" --output "$MEAS_JSON" 2>&1 | tee -a "$LOG" || \
    echo "  [warn] measurement failed (non-fatal)"

echo ""
echo "=== [eval N=$N] DONE ==="
echo "  predictions : $OUT_JSONL"
echo "  metrics     : $METRICS_JSON"
echo "  measurement : $MEAS_JSON"
