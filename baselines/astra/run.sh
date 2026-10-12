#!/usr/bin/env bash
# Astra external baseline (see PREPROCESSING.md).
#   bash run.sh prepare [--no-radgenome] [--check-only] [--workers N]   CPU: download + verify (~108 GB)
#   bash run.sh infer <gpu> [infer.py args]   e.g. infer 0 | infer 1 --shard 1/4 | infer 0 --dry-run --limit 3
#   bash run.sh selfcheck [selfcheck.py args] CPU: no-weights checks (prompt, decoding, keys, preprocessing)
#   bash run.sh merge                         parts/*.csv -> reports.csv
# Exit status of infer: 0 all done, 3 some volumes failed (rerun to retry), 1 aborted / setup error.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
OUT_DEFAULT="$(dirname "$BASE")/runs/external_baselines/ctrate/$ARM"

ensure_env() {
  if [ ! -x "$PY" ] || [ ! -f "$REPO_DIR/infer_one_ct.py" ]; then
    echo "[run.sh] env or official clone missing -> running setup_env.sh"
    bash "$ASTRA_HERE/setup_env.sh"
  fi
}

cmd="${1:-}"
shift || true
case "$cmd" in
  prepare)
    ensure_env
    # hf_xet would keep a second copy of downloaded chunks (up to 10 GiB) under $HF_HOME/xet
    export HF_XET_CHUNK_CACHE_SIZE_BYTES="${HF_XET_CHUNK_CACHE_SIZE_BYTES:-0}"
    exec "$PY" "$ASTRA_HERE/prepare.py" "$@"
    ;;
  infer)
    gpu="${1:-}"
    if [ -z "$gpu" ] || [[ "$gpu" == -* ]]; then
      echo "usage: bash run.sh infer <gpu> [infer.py args]" >&2
      exit 1
    fi
    shift
    ensure_env
    export CUDA_VISIBLE_DEVICES="$gpu"
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1          # all files are local after prepare
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # as sft/scripts/test.sh
    out="$OUT_DEFAULT"                                       # logs go next to the reports
    prev=""
    for a in "$@"; do
      if [ "$prev" = "--out-dir" ]; then out="$a"; fi
      case "$a" in --out-dir=*) out="${a#--out-dir=}" ;; esac
      prev="$a"
    done
    mkdir -p "$out/logs"
    log="$out/logs/infer_gpu${gpu//,/_}_$(date +%Y%m%d_%H%M%S).log"
    echo "[run.sh] CUDA_VISIBLE_DEVICES=$gpu | log: $log"
    set +e
    "$PY" "$ASTRA_HERE/infer.py" "$@" 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    set -e
    echo "[run.sh] infer exit code $rc" | tee -a "$log"
    exit "$rc"
    ;;
  selfcheck)
    ensure_env
    exec "$PY" "$ASTRA_HERE/selfcheck.py" "$@"
    ;;
  merge)
    exec "$PY" "$BASE/common/ctrate.py" --merge "${1:-$OUT_DEFAULT}"
    ;;
  *)
    sed -n '2,7p' "$0" >&2
    exit 1
    ;;
esac
