#!/usr/bin/env bash
# Fire-and-forget FULL CT-RATE val eval for the anatomical (K=49) Qwen3.5-2B run
# (config: anatomical_qwen3_5_2b_eval.yaml — same anatomical arch, val paths
# swapped to the held-out CT-RATE val for a direct comparison to the Perceiver
# arm's 0.4336 RadBERT macro F1 baseline).
#
# Adapted from image_route/scripts/eval_perceiver_fullval.sh (we). Same skeleton:
#   0. Wait for training to finish (idle-log detector) — safe to fire before
#      training ends.
#   1. Pick the right checkpoint (top-level final save, or newest per-epoch
#      fallback if the final save is missing/stale).
#   2. BATCHED generation on the full held-out cohort (1564 scans). The
#      anatomical arm's vision prefix is length-uniform (49 tokens per scan),
#      so batching needs no padding — ~10-20 min wall on one H100.
#   3. BLEU-4 + ROUGE-L + F1-RadGraph + RadBERT Macro/Micro F1 (same pipeline
#      that produced the Perceiver arm's headline numbers), plus
#      measurement-first metrics.
#   4. Push to W&B.
#
# Usage (detached):
#   cd /workspace/code
#   nohup scripts/eval_anatomical_fullval.sh > runs/eval_anatomical_fullval.master.log 2>&1 &
#   tail -f runs/eval_anatomical_fullval.master.log
#
# Optional env overrides:
#   GPU=3            force a GPU index (default: auto-pick first with <5 GB used)
#   BATCH_SIZE=48    generation batch size (default 32)
#   MAX_NEW=384      max new tokens (default 512)
#   NO_WAIT=1        skip the wait loop if training has already finished
#   TRAIN_LOG=path   training log to watch for idle (default runs/${RUN_NAME}.log)
#   IDLE_SECS=180    log-idle seconds meaning "training exited"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
source "$REPO_ROOT/scripts/env.sh"

# ---- fixed to the anatomical run ----
RUN_NAME="anatomical_qwen3_5_2b_lesion"
CFG="image_route/configs/anatomical_qwen3_5_2b_lesion_eval.yaml"    # <- swapped val paths (CT-RATE val)
CKPT_ROOT="/workspace/checkpoints/${RUN_NAME}"
RUN_TAG="$RUN_NAME"
OUT_JSONL="runs/eval_${RUN_TAG}_fullval.jsonl"
METRICS_JSON="runs/eval_${RUN_TAG}_fullval_metrics.json"
MEAS_JSON="runs/eval_${RUN_TAG}_fullval_measurement_metrics.json"
LOG="runs/eval_${RUN_TAG}_fullval.log"
RADBERT_WEIGHTS="/workspace/checkpoints/RadBertClassifier.pth"
GT_LABELS_CSV="/workspace/data/ct_rate/reports/valid_predicted_labels.csv"

# ---- tunables ----
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_NEW="${MAX_NEW:-512}"
TRAIN_LOG="${TRAIN_LOG:-runs/${RUN_NAME}.log}"
IDLE_SECS="${IDLE_SECS:-180}"
POLL="${POLL:-30}"

mkdir -p runs
step() { echo ""; echo "=== [eval] $(date '+%F %T') $* ==="; }

# ---------- 0. wait for training to finish ----------
if [ "${NO_WAIT:-0}" = "1" ]; then
    step "0. NO_WAIT=1 -> skipping wait for training"
elif [ ! -f "$TRAIN_LOG" ]; then
    step "0. training log '$TRAIN_LOG' not found -> assuming training already done"
    echo "  (set TRAIN_LOG=<path> if you want the wait loop to watch a specific log)"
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
            if [ "$STABLE" -ge "$IDLE_SECS" ]; then
                echo "  train log idle >= ${IDLE_SECS}s -> training process has exited."
                break
            fi
        else
            LATEST=$(tr '\r' '\n' < "$TRAIN_LOG" | grep -E '[0-9]+/[0-9]+ \[' | tail -1 || true)
            echo "  [$(date '+%T')] still training: ${LATEST:-<running>}"
            LAST="$NOW_MT"
            STABLE=0
        fi
    done
    echo "  letting final save_trainable() flush projector.pt + adapter/ ..."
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
    if [ "$TOP_MT" -ge "$SUB_MT" ]; then
        CKPT_DIR="$CKPT_ROOT"
        echo "  using top-level final checkpoint (fresh): $CKPT_DIR"
        echo "    projector.pt mtime: $(date -d @"$TOP_MT" '+%F %T')"
    else
        echo "  WARN: top-level projector.pt ($(date -d @"$TOP_MT" '+%F %T')) is OLDER than"
        echo "        newest per-epoch ($(date -d @"$SUB_MT" '+%F %T')) -> top-level looks stale."
    fi
fi
if [ -z "$CKPT_DIR" ]; then
    [ -n "$NEWEST_SUB" ] || { echo "  ERROR: no usable checkpoint under $CKPT_ROOT" >&2; exit 1; }
    CKPT_DIR="$NEWEST_SUB"
    echo "  falling back to newest per-epoch checkpoint: $CKPT_DIR"
fi
[ -d "$CKPT_DIR/adapter" ] && [ -f "$CKPT_DIR/projector.pt" ] \
    || { echo "  ERROR: $CKPT_DIR missing adapter/ or projector.pt" >&2; exit 1; }

# Preflight: adapter + projector must be readable by us.
ADAPTER_ST="$CKPT_DIR/adapter/adapter_model.safetensors"
UNREADABLE=""
[ -r "$ADAPTER_ST" ]            || UNREADABLE="$UNREADABLE $ADAPTER_ST"
[ -r "$CKPT_DIR/projector.pt" ] || UNREADABLE="$UNREADABLE $CKPT_DIR/projector.pt"
if [ -n "$UNREADABLE" ]; then
    echo "  ERROR: checkpoint file(s) not readable by $(whoami):" >&2
    for f in $UNREADABLE; do echo "         $(stat -c '%A %U:%G' "$f" 2>/dev/null) $f" >&2; done
    echo "  FIX — run as the checkpoint owner (the user who trained), or:" >&2
    echo "         find $CKPT_ROOT -name '*.safetensors' -exec chmod a+r {} +" >&2
    exit 4
fi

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
        GPU=$(pick_gpu || true)
        [ -n "$GPU" ] && break
        echo "  no free GPU yet (attempt $attempt) — waiting for memory to release..."
        sleep 20
    done
    [ -n "$GPU" ] || { echo "  ERROR: no free GPU (<5 GB) after retries" >&2; \
                       nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv >&2; exit 2; }
    echo "  auto-selected GPU=$GPU"
fi

# ---------- 3. batched inference ----------
step "3. batched generation on full CT-RATE val (batch=$BATCH_SIZE, max_new=$MAX_NEW)"
echo "  checkpoint : $CKPT_DIR"
echo "  config     : $CFG"
echo "  output     : $OUT_JSONL"
echo "  progress   : wc -l $OUT_JSONL   (out of ~1564)"
CUDA_VISIBLE_DEVICES="$GPU" uv run python -m vlm_rrg.models.vlm_3d.infer \
    --config "$CFG" \
    --checkpoint "$CKPT_DIR" \
    --output "$OUT_JSONL" \
    --n 999999 \
    --split validation \
    --max-new-tokens "$MAX_NEW" \
    --batch-size "$BATCH_SIZE" \
    2>&1 | tee "$LOG"
echo "  predictions written: $(wc -l < "$OUT_JSONL") rows -> $OUT_JSONL"

# ---------- 4. report metrics ----------
step "4. report metrics: BLEU-4 + ROUGE-L + F1-RadGraph (+ RadBERT F1 if weights present)"
RADBERT_FLAGS=""
if [ -f "$RADBERT_WEIGHTS" ] && [ -f "$GT_LABELS_CSV" ]; then
    RADBERT_FLAGS="--radbert --radbert-weights $RADBERT_WEIGHTS --gt-labels-csv $GT_LABELS_CSV"
    echo "  RadBERT weights + GT labels found -> enabling RadBERT Macro/Micro F1"
else
    echo "  RadBERT weights or GT labels missing -> skipping RadBERT F1"
fi
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="$GPU" uv run python -m vlm_rrg.eval.report_metrics \
    "$OUT_JSONL" \
    --clinical \
    $RADBERT_FLAGS \
    2>&1 | tee -a "$LOG"

python - "$LOG" "$METRICS_JSON" <<'PY'
import json, re, sys
log_path, out_path = sys.argv[1:3]
text = open(log_path).read()
starts = [m.start() for m in re.finditer(r'^\{', text, flags=re.MULTILINE)]
if not starts:
    print("[metrics] no JSON found in log", file=sys.stderr); sys.exit(1)
raw = text[starts[-1]:]
for end in range(len(raw), 0, -1):
    try:
        summary = json.loads(raw[:end]); break
    except json.JSONDecodeError:
        continue
else:
    print("[metrics] could not parse JSON from log", file=sys.stderr); sys.exit(1)
with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"[metrics] saved -> {out_path}")
PY

# ---------- 5. measurement-first metrics (non-fatal) ----------
step "5. measurement metrics: recall + w2mm + MAE + emission"
if uv run python -m vlm_rrg.eval.measurement_metrics \
        --predictions "$OUT_JSONL" \
        --output      "$MEAS_JSON" 2>&1 | tee -a "$LOG"; then
    python - "$METRICS_JSON" "$MEAS_JSON" <<'PY'
import json, sys
metrics_path, meas_path = sys.argv[1:3]
with open(metrics_path) as f: m = json.load(f)
with open(meas_path) as f: m["measurement"] = json.load(f)
with open(metrics_path, "w") as f: json.dump(m, f, indent=2)
print(f"[measurement] merged into {metrics_path}")
PY
else
    echo "  [warn] measurement metrics failed — continuing (non-fatal)."
fi

# ---------- 6. push to W&B (non-fatal) ----------
step "6. push metrics to W&B"
CUDA_VISIBLE_DEVICES="$GPU" uv run python - "$METRICS_JSON" "$CKPT_DIR" "eval_${RUN_TAG}" <<'PY' || echo "  [warn] wandb log failed — metrics still on disk."
import json, os, sys
metrics_path, ckpt_dir, run_name = sys.argv[1:4]
with open(metrics_path) as f:
    metrics = json.load(f)
try:
    import wandb
except ImportError:
    print("[wandb] not installed; metrics saved to disk only"); sys.exit(0)
wandb.init(project=os.environ.get("WANDB_PROJECT", "vlm_rrg"),
           name=run_name, job_type="eval",
           config={"checkpoint": ckpt_dir, "arm": "anatomical_lesion"})
flat = {}
def _walk(prefix, obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk(f"{prefix}/{k}" if prefix else k, v)
    elif isinstance(obj, (int, float)):
        flat[prefix] = obj
_walk("eval", metrics)
wandb.log(flat)
print(f"[wandb] logged {len(flat)} scalars to {wandb.run.name} ({wandb.run.url})")
wandb.finish()
PY

step "done"
echo "  checkpoint  : $CKPT_DIR"
echo "  predictions : $OUT_JSONL"
echo "  metrics     : $METRICS_JSON"
echo "  log         : $LOG"
