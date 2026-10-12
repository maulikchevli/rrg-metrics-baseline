#!/usr/bin/env bash
# =============================================================================
# BLAZING-FAST effusion pass (run_effusion_fast.py): ISA-L load + threaded prefetch +
# GPU-resident preprocessing + BATCHED sliding window (fills the H100) + cuDNN warmup.
# Correctness-gated (batched vs nnU-Net reference on vol 1) + affine self-check -> aborts if wrong.
#
#   GPUS=1,2,3 PER_GPU=2 bash scripts/run_effusion_fast.sh     # launch (detached tmux)
#   tmux attach -t effusion_fast
#
# TOPOLOGY: fewer/heavier workers (the '45s load' was 12-way contention, not decode). Start 2/GPU;
# each worker prefetches internally. Raise only if nvtop shows GPU util headroom AND no IO stall.
# Requires isal + monai in .venv_unified (uv pip install isal monai). Caches -> /workspace/data/cache.
# =============================================================================
set -uo pipefail
REPO="/workspace/code"
MB="${REPO}/shared/segmentation_toolbox"
VPY="${PYTHON:-python}"
MANIFEST="${MANIFEST:-${REPO}/text_route/report_writer/data/cohorts/full_train_seg_manifest.csv}"
GPUS="${GPUS:-1,2,3}"
PER_GPU="${PER_GPU:-2}"
TILE_STEP="${TILE_STEP:-0.5}"           # 0.7 for effusion only AFTER the Dice A/B
SW_BATCH="${SW_BATCH:-8}"
CACHE="${CACHE:-/workspace/data/cache/measure_cache}"
LOGDIR="${MB}/logs"
SESSION="effusion_fast"

[[ -x "$VPY" ]]      || { echo "REFUSING: venv missing $VPY"; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "REFUSING: manifest missing $MANIFEST"; exit 1; }
"$VPY" -c "import isal, monai" 2>/dev/null || { echo "REFUSING: need isal+monai — uv pip install --python $VPY isal monai"; exit 1; }

if [[ -z "${TMUX:-}" && "${1:-}" != "--in-tmux" ]]; then
  command -v tmux >/dev/null || { echo "install tmux, or: nohup bash $0 --in-tmux &"; exit 1; }
  mkdir -p "$LOGDIR"
  tmux has-session -t "$SESSION" 2>/dev/null && { echo "killing old $SESSION"; tmux kill-session -t "$SESSION"; }
  pkill -f 'run_effusion_fast\.py' 2>/dev/null && { echo "killed stale"; sleep 3; } || true
  tmux new-session -d -s "$SESSION" \
    "GPUS='${GPUS}' PER_GPU='${PER_GPU}' MANIFEST='${MANIFEST}' TILE_STEP='${TILE_STEP}' SW_BATCH='${SW_BATCH}' bash '$0' --in-tmux; echo; echo '=== effusion_fast finished/paused (Ctrl-b d) ==='; read _"
  echo "Launched tmux '${SESSION}' on GPUs ${GPUS} (${PER_GPU}/GPU, tile_step=${TILE_STEP}, sw_batch=${SW_BATCH})."
  echo "  watch: tmux attach -t ${SESSION}   logs: ${LOGDIR}/efffast_*.log"
  exit 0
fi

export TOTALSEG_HOME_DIR="${TOTALSEG_HOME_DIR:-${MB}/.totalseg}"
export TMPDIR="${TMPDIR:-${CACHE}/.tmp_efffast}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${CACHE}/.mpl}"
export HF_HOME="${HF_HOME:-${CACHE}/.hf_cache}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$LOGDIR" 2>/dev/null || true
cd "$MB"

IFS=',' read -ra G <<< "$GPUS"; K=${#G[@]}; W=$(( K * PER_GPU ))
echo "[effusion_fast] $(date +%F' '%T)  ${W} workers over ${K} GPU(s) (${PER_GPU}/GPU)"
pids=()
for (( i=0; i<W; i++ )); do
  g="${G[$(( i % K ))]}"
  log="${LOGDIR}/efffast_w$(printf '%02d' "$i")_gpu${g}.log"
  "$VPY" run_effusion_fast.py --manifest "$MANIFEST" --gpu "$g" --shard "${i}/${W}" \
    --skip-existing --tile-step "$TILE_STEP" --sw-batch "$SW_BATCH" > "$log" 2>&1 &
  pids+=($!); echo "  w$(printf '%02d' "$i") -> GPU ${g}  ($(basename "$log"))"
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "[effusion_fast] all workers exited (${fail} non-zero). Re-run to resume."
