#!/usr/bin/env bash
# Reg2RG external baseline (CT-RATE validation, 1,564 volumes).
#
#   bash run.sh prepare [--skip-model-check] [--remove-mask-tar]   # CPU: env + downloads + verify (~17 GB)
#   bash run.sh infer <gpu> [infer.py args]                         # e.g. infer 0 --shard 0/4
#   bash run.sh infer <gpu> --dry-run --limit 3                      # preprocessing only, no weights
#   bash run.sh merge                                               # parts/*.csv -> reports.csv
#
# 4 GPUs: for g in 0 1 2 3; do bash run.sh infer $g --shard $g/4 & done; wait; bash run.sh merge
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
OUT_DIR="$(cd "$BASE/.." && pwd)/runs/external_baselines/ctrate/$ARM"
LOG_DIR="$OUT_DIR/logs"

need_env() {
  if [ ! -x "$PY" ] || [ ! -d "$CLONE/.git" ]; then
    echo "[run.sh] env/clone missing: run \`bash $ARM_DIR/run.sh prepare\` (or setup_env.sh) first" >&2
    exit 1
  fi
}

cmd="${1:-}"; shift || true
case "$cmd" in
  setup)
    bash "$ARM_DIR/setup_env.sh"
    ;;
  prepare)
    bash "$ARM_DIR/setup_env.sh"
    "$PY" "$ARM_DIR/prepare.py" "$@"
    ;;
  infer)
    gpu="${1:-}"; shift || true
    if [ -z "$gpu" ] || ! [[ "$gpu" =~ ^[0-9]+$ ]]; then
      echo "usage: bash run.sh infer <gpu-index> [infer.py args]" >&2; exit 2
    fi
    need_env
    export CUDA_VISIBLE_DEVICES="$gpu"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
    # DataLoader workers pass tensors over AF_UNIX sockets created under $TMPDIR; the long
    # _work path exceeds the 107-byte socket-path limit. A short symlink to the same dir fixes it.
    short="/tmp/r2r-$(id -u)"
    if { [ -L "$short" ] || [ ! -e "$short" ]; } && ln -sfn "$TMPDIR" "$short" 2>/dev/null; then
      export TMPDIR="$short"
    fi
    mkdir -p "$LOG_DIR"
    log="$LOG_DIR/infer_gpu${gpu}_$(date +%Y%m%d_%H%M%S).log"
    echo "[run.sh] GPU $gpu -> log $log"
    set +e
    "$PY" "$ARM_DIR/infer.py" "$@" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    set -e
    echo "[run.sh] infer exit code $rc" | tee -a "$log"
    exit "$rc"
    ;;
  merge)
    need_env
    "$PY" "$BASE/common/ctrate.py" --merge "$OUT_DIR"
    ;;
  *)
    sed -n '2,9p' "$0" >&2
    exit 2
    ;;
esac
