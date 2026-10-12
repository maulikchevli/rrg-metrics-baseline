#!/usr/bin/env bash
# MedARC external baseline (CT-RATE validation, 1,564 volumes). See PREPROCESSING.md.
#   bash run.sh infer <gpu> [infer.py args]   e.g. infer 0 --shard 0/8 | infer 0 --limit 2
#   bash run.sh dry-run [infer.py args]       CPU: manifest + official dry-run (no model)
#   bash run.sh merge                         parts/*.csv -> reports.csv
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
OUT_DIR="$(cd "$BASE/.." && pwd)/runs/external_baselines/ctrate/$ARM"

cmd="${1:-}"; shift || true
case "$cmd" in
  infer)
    gpu="${1:-}"; shift || true
    if ! [[ "$gpu" =~ ^[0-9]+$ ]]; then echo "usage: bash run.sh infer <gpu> [infer.py args]" >&2; exit 2; fi
    export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID
    mkdir -p "$OUT_DIR/logs"
    log="$OUT_DIR/logs/infer_gpu${gpu}_$(date +%Y%m%d_%H%M%S).log"
    echo "[run.sh] GPU $gpu -> log $log"
    set +e
    "$PY" -u "$ARM_DIR/infer.py" "$@" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    set -e
    echo "[run.sh] infer exit code $rc" | tee -a "$log"
    exit "$rc"
    ;;
  dry-run)
    exec "$PY" -u "$ARM_DIR/infer.py" --dry-run "$@"
    ;;
  merge)
    exec "$PY" "$BASE/common/ctrate.py" --merge "$OUT_DIR"
    ;;
  *)
    sed -n '2,5p' "$0" >&2
    exit 2
    ;;
esac
