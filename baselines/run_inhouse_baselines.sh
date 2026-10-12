#!/usr/bin/env bash
# =============================================================================
# Fire-and-forget: external baselines zero-shot on the in-house chest-CT test set (2,953 volumes,
# common/cohort.py), then German label-F1 (RATE-87 + Qwen3-30B judge) with the original evaluation/inhouse_rate pipeline.
#
#   bash /workspace/code/baselines/run_inhouse_baselines.sh     # detaches
#   ARMS="astra" bash .../run_inhouse_baselines.sh            # subset (default: "astra medarc")
#
# Order (waits instead of competing for GPU memory):
#   1. wait until the CT-RATE MedARC chain (medarc/launch_then_resume_ker.sh) is done, then Astra: 8 jobs over the 4 GPUs
#   2. wait until no MedARC / Ker-VLJEPA job runs, then MedARC: 8 jobs over the 4 GPUs
#   3. each arm: merge -> runs/external_baselines/inhouse/<arm>/{reports.csv,rate_arm.csv}; rate_arm.csv is
#      copied to evaluation/inhouse_rate/arms/<arm>.csv (an existing file is never overwritten)
#   4. ARMS="<arms>" run_german_f1.sh (serves the judge on JUDGE_GPU, default 3; skips arms already scored)
# Logs: runs/external_baselines/logs/inhouse/{all.log,<arm>/shard<i>.log}
# =============================================================================
set -uo pipefail
EB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$EB")"
OUT="$REPO/runs/external_baselines/inhouse"
L="$REPO/runs/external_baselines/logs/inhouse"
RATE_DIR=/workspace/code/evaluation/inhouse_rate
mkdir -p "$L" "$OUT"
if [ "${1:-}" != "--foreground" ]; then
  setsid nohup bash "$0" --foreground >> "$L/all.log" 2>&1 < /dev/null &
  echo "started (pid $!). Log: tail -f $L/all.log"
  exit 0
fi
ARMS=${ARMS:-astra medarc}
JUDGE_GPU=${JUDGE_GPU:-3}
cd "$EB"
say() { echo "[$(date '+%F %T')] $*"; }
wait_for_free() {   # pattern...: block while any process matching one of them runs
  local p busy
  while :; do
    busy=""
    for p in "$@"; do pgrep -f "$p" > /dev/null && busy=1; done
    [ -z "$busy" ] && return 0
    sleep 60
  done
}

run_arm() {
  local arm=$1 i
  mkdir -p "$L/$arm"
  say "=== $arm on in-house: 8 jobs over 4 GPUs"
  for i in 0 1 2 3 4 5 6 7; do
    bash "$EB/$arm/run.sh" infer $((i % 4)) --cohort inhouse --shard "$i/8" --out-dir "$OUT/$arm" \
      > "$L/$arm/shard$i.log" 2>&1 &
    sleep 30
  done
  wait
  /usr/bin/python3 -m common.cohort --merge inhouse "$OUT/$arm"
  if [ -f "$RATE_DIR/arms/$arm.csv" ]; then
    say "$RATE_DIR/arms/$arm.csv exists: not overwritten (copy $OUT/$arm/rate_arm.csv by hand to replace it)"
  else
    cp "$OUT/$arm/rate_arm.csv" "$RATE_DIR/arms/$arm.csv" && say "copied -> $RATE_DIR/arms/$arm.csv"
  fi
}

say "=== in-house baselines: arms=[$ARMS]"
done_arms=()
for arm in $ARMS; do
  case "$arm" in
    astra) say "waiting until the CT-RATE MedARC chain is done"
           wait_for_free "medarc/launch_then_resume_ker.sh" "medarc/infer.py" ;;
    *)     say "waiting until no MedARC / Ker-VLJEPA job runs"
           wait_for_free "medarc/launch_then_resume_ker.sh" "medarc/infer.py" "ker_vljepa_3b/infer.py" ;;
  esac
  run_arm "$arm" && done_arms+=("$arm")
done

say "=== German label-F1 (RATE-87) for: ${done_arms[*]}"
ARMS="${done_arms[*]}" GPU="$JUDGE_GPU" bash "$RATE_DIR/run_german_f1.sh" >> "$L/rate_german_f1.log" 2>&1
say "=== done (RATE exit $?); table: $RATE_DIR/results/f1_table.md"
