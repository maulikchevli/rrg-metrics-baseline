#!/usr/bin/env bash
# MedGemma 1.5 4B (google/medgemma-1.5-4b-it) on the CT-RATE validation set (1,564 volumes).
#
#   bash run.sh prepare                    # CPU: env + clone (setup_env.sh if needed), official
#                                          #      weights -> $HF_HOME (8.64 GB, gated), verify,
#                                          #      data check, 1-volume preprocessing smoke test
#   bash run.sh infer <gpu> [infer.py args] # e.g. bash run.sh infer 0 --shard 0/4
#   bash run.sh dry-run [infer.py args]    # CPU: preprocessing + tokenization only
#   bash run.sh check [check_official.py args]  # CPU: official DICOM path == runner path
#
# infer exit codes: 0 all requested volumes written; 1 some volumes failed (re-run to
# retry; finished volumes are skipped); 2 aborted after 5 consecutive failures.
# Outputs: runs/external_baselines/ctrate/medgemma15_4b/parts/<tag>.csv (+ .raw.jsonl);
# merge with: python ../common/ctrate.py --merge runs/external_baselines/ctrate/medgemma15_4b
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

usage() { sed -n '2,15p' "$0" >&2; exit 2; }

env_ok() {
  [ -x "$PY" ] && [ -d "$CLONE/.git" ] && [ "$(git -C "$CLONE" rev-parse HEAD 2>/dev/null)" = "$OFFICIAL_COMMIT" ] \
    && "$PY" -c "import torch, torchvision, transformers, accelerate, nibabel, pydicom, PIL" 2>/dev/null
}

cmd="${1:-}"
[ -n "$cmd" ] || usage
shift

case "$cmd" in
  prepare)
    if ! env_ok; then
      echo "[prepare] env/clone missing or incomplete -> setup_env.sh"
      bash "$ARM_DIR/setup_env.sh"
    fi
    env_ok || { echo "[prepare] ERROR: env still broken after setup_env.sh" >&2; exit 1; }
    echo "[prepare] env OK: $ENV_DIR | clone $(git -C "$CLONE" rev-parse --short HEAD) | HF_HOME=$HF_HOME"
    mkdir -p "$HF_HOME"
    export HF_XET_CHUNK_CACHE_SIZE_BYTES=0   # no second on-disk copy of the shards
    # PREPARE_ONLY_SMALL=1 skips the two weight shards (testing the flow without 8.6 GB)
    hf_env "$PY" "$ARM_DIR/prepare_weights.py" ${PREPARE_ONLY_SMALL:+--only-small}
    "$PY" - "$BASE" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from common.ctrate import eval_volumes, volume_path
vols = eval_volumes()
missing = [v for v in vols if not volume_path(v).exists()]
print(f"[prepare] CT-RATE eval volumes: {len(vols)} listed, {len(missing)} missing {missing[:3]}")
sys.exit(1 if missing or len(vols) != 1564 else 0)
PY
    echo "[prepare] smoke test: preprocessing + tokenization of 1 volume with the downloaded files"
    HF_HUB_OFFLINE=1 "$PY" "$ARM_DIR/infer.py" --dry-run --limit 1 > "$TMPDIR/prepare_dryrun.log" 2>&1 \
      || { cat "$TMPDIR/prepare_dryrun.log" >&2; echo "[prepare] ERROR: dry-run failed" >&2; exit 1; }
    grep -q "model files: .*(hf-cache)" "$TMPDIR/prepare_dryrun.log" \
      || { cat "$TMPDIR/prepare_dryrun.log" >&2; echo "[prepare] ERROR: dry-run did not use the downloaded snapshot" >&2; exit 1; }
    grep -E "pixel_values|input_ids" "$TMPDIR/prepare_dryrun.log"
    echo "[prepare] OK - next: bash $ARM_DIR/run.sh infer <gpu> [--shard i/n]"
    ;;
  infer)
    gpu="${1:-}"
    [[ "$gpu" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "usage: bash run.sh infer <gpu> [infer.py args]" >&2; exit 2; }
    shift
    env_ok || { echo "[infer] ERROR: env/clone missing; run: bash $ARM_DIR/run.sh prepare" >&2; exit 1; }
    export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    echo "[infer] $(date '+%F %T') GPU $gpu | $PY $ARM_DIR/infer.py $*"
    exec "$PY" "$ARM_DIR/infer.py" "$@"
    ;;
  dry-run)
    env_ok || { echo "[dry-run] ERROR: env/clone missing; run: bash $ARM_DIR/run.sh prepare" >&2; exit 1; }
    HF_HUB_OFFLINE=1 exec "$PY" "$ARM_DIR/infer.py" --dry-run "$@"
    ;;
  check)
    env_ok || { echo "[check] ERROR: env/clone missing; run: bash $ARM_DIR/run.sh prepare" >&2; exit 1; }
    HF_HUB_OFFLINE=1 exec "$PY" "$ARM_DIR/check_official.py" "$@"
    ;;
  *) usage ;;
esac
