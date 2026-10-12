#!/usr/bin/env bash
# =============================================================================
# Fire-and-forget: CT-RATE validation reports (1,564 studies) for the external
# 3D-CT report-generation baselines, scheduled over the GPUs. Detaches itself.
#
#   bash /workspace/code/baselines/launch_ctrate.sh
#   bash /workspace/code/baselines/status.sh   # progress
#   bash /workspace/code/baselines/stop.sh     # stop all
#
# Per arm: prepare (download weights/data, CPU) -> 2-volume smoke test on one GPU ->
# SHARDS shards on whichever GPUs are free (one job per GPU; a GPU busy with another
# user's process is waited on). Failing arms are skipped, the rest carry on.
# Re-running resumes: volumes that already have a report are skipped.
#
# Overrides (env): GPUS=0,1,2,3  ARMS=medgemma15_4b,astra  SHARDS=4
#                  EXTRA="--limit 20" (pilot)  GPU_FREE_MB=4000  SKIP_SMOKE=1
# Output: runs/external_baselines/ctrate/<arm>/reports.csv  (VolumeName,generated_report)
# Logs:   runs/external_baselines/logs/{launch.log,summary.tsv,<arm>/*.log}
# =============================================================================
set -uo pipefail
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$BASE")"
LOGDIR="$REPO/runs/external_baselines/logs"
mkdir -p "$LOGDIR" "$BASE/_work/tmp"

GPUS=${GPUS:-0,1,2,3}
ARMS=${ARMS:-medgemma15_4b,btb3d,reg2rg,clinfusion_8b,astra,ct_agrg}
SHARDS=${SHARDS:-4}
EXTRA=${EXTRA:-}
GPU_FREE_MB=${GPU_FREE_MB:-4000}
PY=$(command -v python3)

if [[ "${1:-}" != "--foreground" ]]; then
  pid=$(cat "$LOGDIR/scheduler.pid" 2>/dev/null)
  wait_cmd=""
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    if [ -z "${QUEUE:-}" ]; then
      echo "already running (scheduler pid $pid). Progress: bash $BASE/status.sh"
      echo "To start these arms once it finishes: QUEUE=1 ARMS=... bash $0"; exit 1
    fi
    wait_cmd="while kill -0 $pid 2>/dev/null; do sleep 60; done; "   # QUEUE=1: start after it
  fi
  GPUS="$GPUS" ARMS="$ARMS" SHARDS="$SHARDS" EXTRA="$EXTRA" GPU_FREE_MB="$GPU_FREE_MB" \
    setsid nohup bash -c "${wait_cmd}exec bash '$0' --foreground" >> "$LOGDIR/launch.log" 2>&1 < /dev/null &
  echo "${wait_cmd:+queued behind scheduler pid $pid; }launched (pid $!), arms=[$ARMS] gpus=[$GPUS]"
  echo "  log:      tail -f $LOGDIR/launch.log"
  echo "  progress: bash $BASE/status.sh"
  echo "  stop:     bash $BASE/stop.sh"
  exit 0
fi

# Root FS is nearly full: keep every cache on /workspace. Each run.sh sets its own as well.
export TMPDIR="$BASE/_work/tmp"
export HF_HOME="${HF_HOME:-/workspace/data/hf_cache}"
export XDG_CACHE_HOME="$BASE/_work/xdg-cache"
export PIP_CACHE_DIR="$BASE/_work/pip-cache"

echo
echo "=== $(date '+%F %T') launch: arms=[$ARMS] gpus=[$GPUS] shards=$SHARDS extra=[${EXTRA:--}]"
echo "--- HF account (token from \$HF_HOME/token or HF_TOKEN):"
TOKEN="${HF_TOKEN:-$(cat "$HF_HOME/token" 2>/dev/null)}"
if [ -z "$TOKEN" ]; then
  echo "  WARNING: no HF token found; gated downloads will fail"
else
  curl -s -m 20 -H "Authorization: Bearer $TOKEN" https://huggingface.co/api/whoami-v2 \
    | "$PY" -c "import json,sys; print('  logged in as', json.load(sys.stdin).get('name'))" 2>/dev/null \
    || echo "  WARNING: could not reach huggingface.co"
fi
echo "--- disk:"; df -h / /workspace 2>/dev/null | sed 's/^/  /'
echo "--- GPUs:"
if gpu=$(nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader 2>/dev/null); then
  echo "$gpu" | sed 's/^/  /'
else
  echo "  WARNING: nvidia-smi failed"
fi

SMOKE_FLAG=(); [ -n "${SKIP_SMOKE:-}" ] && SMOKE_FLAG=(--skip-smoke)
"$PY" "$BASE/schedule.py" --gpus "$GPUS" --arms "$ARMS" --shards "$SHARDS" \
  --extra="$EXTRA" --gpu-free-mb "$GPU_FREE_MB" "${SMOKE_FLAG[@]}"
echo "=== $(date '+%F %T') launcher finished"
bash "$BASE/status.sh"
