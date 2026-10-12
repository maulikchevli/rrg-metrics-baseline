#!/usr/bin/env bash
# ClinFusion-8B on the CT-RATE validation eval set (arm: clinfusion_8b). See PREPROCESSING.md.
#   bash run.sh setup                    # = bash setup_env.sh (idempotent env build)
#   bash run.sh prepare [--check-access] # CPU: download + verify checkpoints (~44 GB) into $HF_HOME, link into the clone
#   bash run.sh infer <gpu> [infer.py args]   # e.g. bash run.sh infer 0 --shard 0/4
#   bash run.sh dryrun --limit 3         # real preprocessing + official-chain equality + prompt + meta model (no GPU)
#   bash run.sh merge                    # parts/*.csv -> reports.csv
# Exit code is non-zero on any failure (infer: also when some volumes failed; re-running resumes them).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

cmd="${1:-}"; shift || true
case "$cmd" in
  setup)
    exec bash "$ARM_DIR/setup_env.sh" "$@"
    ;;
  prepare)
    [ -x "$PY" ] || { echo "ERROR: env missing ($PY); run: bash $ARM_DIR/setup_env.sh" >&2; exit 2; }
    hf_env "$PY" "$ARM_DIR/prepare.py" "$@"
    ;;
  infer)
    gpu="${1:-}"; shift || true
    [[ "$gpu" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "usage: bash run.sh infer <gpu> [infer.py args]" >&2; exit 2; }
    [ -x "$PY" ] || { echo "ERROR: env missing ($PY); run: bash $ARM_DIR/setup_env.sh" >&2; exit 2; }
    export CUDA_VISIBLE_DEVICES="$gpu"
    unset LOCAL_RANK RANK WORLD_SIZE   # the official adapter places the model on cuda:${LOCAL_RANK:-0}
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    export TOKENIZERS_PARALLELISM=false
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # everything is local after `prepare`; never hang on the network
    LOGDIR="$WORK/logs/$ARM"; mkdir -p "$LOGDIR"
    LOG="$LOGDIR/infer_gpu${gpu//,/-}_$(date +%Y%m%d_%H%M%S)_$$.log"
    echo "[run.sh] CUDA_VISIBLE_DEVICES=$gpu  log: $LOG"
    set +e
    hf_env "$PY" -u "$ARM_DIR/infer.py" "$@" 2>&1 | tee -a "$LOG"
    rc=${PIPESTATUS[0]}
    set -e
    echo "[run.sh] infer.py exit code $rc  (log: $LOG)"
    exit "$rc"
    ;;
  dryrun)   # = infer with --dry-run, no GPU needed
    [ -x "$PY" ] || { echo "ERROR: env missing ($PY); run: bash $ARM_DIR/setup_env.sh" >&2; exit 2; }
    export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$PY" -u "$ARM_DIR/infer.py" --dry-run "$@"
    ;;
  merge)
    out="${1:-$BASE/../runs/external_baselines/ctrate/$ARM}"
    exec "$PY" "$BASE/common/ctrate.py" --merge "$out"
    ;;
  *)
    sed -n '2,8p' "$0"; exit 2
    ;;
esac
