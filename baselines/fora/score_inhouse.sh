#!/usr/bin/env bash
# Score FORA's two in-house arms (inhouse/fora = measurements off, inhouse/fora_meas = measurements on) with the same
# scoring stages as every other in-house re-run row (inhouse_rerun/scoring/score.sh), then resume CT-RATE.
# Detaches; log: runs/external_baselines/fora_launch/logs/score_inhouse.log
#   bash baselines/fora/score_inhouse.sh          pause CT-RATE, score, resume CT-RATE
#   bash baselines/fora/score_inhouse.sh status
# Stages per arm (score.sh): ih_stage (rate_de/arms/<stem>.csv, a new file) -> ih_rate87 (German RATE-87 judge, all
# GPUs, ~17 min) -> ih_labels (macro-F1, CRG, measurement; CPU) -> ih_ctfb (CT-FineBench judge, all GPUs, ~7 min) ->
# ih_loc (location; CPU) -> ih_paper (A2/A3/B1 with chance gains; CPU). Already-complete stages are skipped.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="$(cd "$HERE/../.." && pwd)"
STATE="$R/runs/external_baselines/fora_launch"
LOG="$STATE/logs/score_inhouse.log"
SC="$R/baselines/inhouse_rerun/scoring/score.sh"
mkdir -p "$STATE/logs"

say() { echo "$(date '+%F %T') $*"; }

main() {
  echo $$ > "$STATE/score_inhouse.pid"
  say "pausing CT-RATE"
  bash "$HERE/run_fast.sh" stop
  for i in $(seq 1 90); do
    n=0
    if [ -s "$STATE/worker.pids" ]; then
      while read -r p; do [ -n "$p" ] && kill -0 "$p" 2>/dev/null && n=$((n + 1)); done < "$STATE/worker.pids"
    fi
    [ "$n" -eq 0 ] && break
    sleep 5
  done
  for i in $(seq 1 120); do   # every GPU must be (nearly) free for the exclusive judges
    low=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1 < 80000' | wc -l)
    [ "$low" -eq 0 ] && break
    sleep 10
  done
  say "GPUs free; scoring"
  export RATE_DIR=/workspace/code/shared/segmentation_inhouse/rate_de GPUS=0,1,2,3 \
         SCORING_RUNS="$R/runs/external_baselines" SCORING_WORK="$R/runs/external_baselines/inhouse_rerun" \
         SCORING_RATE_BATCH=8192 SCORING_JUDGE_UTIL=0.5
  for spec in "fora|FORA (meas. off)" "fora_meas|FORA (meas. on)"; do
    stem=${spec%%|*}
    export SCORING_SRC="$R/runs/external_baselines/inhouse/$stem" SCORING_DISPLAY="${spec#*|}"
    for st in ih_stage ih_rate87 ih_labels ih_ctfb ih_loc ih_paper; do
      if bash "$SC" done "$st" "$stem" >/dev/null 2>&1; then say "$stem $st: already complete"; continue; fi
      say "$stem $st: start"
      if bash "$SC" run "$st" "$stem"; then
        say "$stem $st: OK"
      else
        say "$stem $st: FAILED (rc $?); skipping the remaining stages of $stem"
        break
      fi
    done
  done
  say "scoring finished; resuming CT-RATE"
  FORA_CHUNK="${FORA_CHUNK:-24}" bash "$HERE/run_fast.sh" start ctrate
  rm -f "$STATE/score_inhouse.pid"
  say "done"
}

case "${1:-start}" in
  start)
    if [ -f "$STATE/score_inhouse.pid" ] && kill -0 "$(cat "$STATE/score_inhouse.pid")" 2>/dev/null; then
      echo "already running (pid $(cat "$STATE/score_inhouse.pid")); log: $LOG"; exit 1
    fi
    command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU visible (run on the GPU host)" >&2; exit 1; }
    setsid nohup bash "$HERE/score_inhouse.sh" _main >> "$LOG" 2>&1 < /dev/null &
    echo "started (pid $!): pauses CT-RATE, scores FORA in-house (about 1 h), then resumes CT-RATE. Log: $LOG"
    ;;
  _main) main ;;
  status) grep -E "start|OK|FAILED|complete|resuming|done|pausing|GPUs free" "$LOG" 2>/dev/null | tail -n 20 ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
