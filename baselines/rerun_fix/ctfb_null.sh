#!/usr/bin/env bash
# CT-FineBench chance level (CT-RATE): every system's own reports judged against other studies' CTFB questions (one
# derangement) + the control row (another study's reference), with the same scorer and live judge as the observed CTFB
# (ctfb_judge/score_ctfb.py, Qwen3-30B-A3B-FP8 as "qwen", temperature 0). Inputs from
# evaluation/story_checks/C3_ctfb_null/build_null_inputs.py. Starts when the in-house JEPA run (run_all.sh,
# TAG=jepa_inhouse) has finished; judges on all 4 GPUs (judged.sh, shared judge lock). ~435k judge calls, ~30-40 min.
#   bash ctfb_null.sh start|status|stop        Output: runs/external_baselines/ci/ctfb_null_fix1012/{per_scan,bootstrap}
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; EB="$(cd "$D/.." && pwd)"; R="$(cd "$EB/.." && pwd)"
SL="$R/runs/external_baselines/logs/rerun_fix"; PIDF="$SL/ctfb_null.pid"; LOG="$SL/ctfb_null.log"
OUT="$R/runs/external_baselines/ci/ctfb_null_fix1012"; PYV="$R/.venv/bin/python"
alive(){ [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
say(){ echo "[$(date '+%F %T')] $*"; }
mkdir -p "$SL"
case "${1:-}" in
  start)
    alive && { echo "already running (pgid $(cat "$PIDF")); log $LOG"; exit 0; }
    setsid nohup bash "$0" _driver >>"$LOG" 2>&1 </dev/null &
    sleep 1; echo "started; log $LOG"; tail -n 2 "$LOG" ;;
  _driver)
    echo $$ >"$PIDF"
    J="$SL/run_jepa_inhouse.pid"
    while [ -f "$J" ] && kill -0 "$(cat "$J")" 2>/dev/null; do sleep 30; done      # in-house JEPA scoring first
    specs=()
    for f in "$OUT"/inputs/*.csv; do specs+=("$(basename "$f" .csv)=$f"); done
    say "${#specs[@]} arms: ${specs[*]##*/}"
    GPUS=0,1,2,3 GPU_MEM_UTIL=0.85 PORT0=8400 SERVED=qwen LOGDIR="$SL/judges_ctfb_null" bash "$D/judged.sh" \
      bash -c '"$0" -u "$1/ctfb_judge/score_ctfb.py" "$2" "$JUDGE_URLS" "${@:3}"' "$PYV" "$EB" "$OUT" "${specs[@]}"
    say "CTFB null exit $?"; say "all done"; rm -f "$PIDF" ;;
  status)
    alive && echo "running (pgid $(cat "$PIDF"))" || echo "not running"
    tail -n 3 "$LOG" 2>/dev/null | cut -c1-200
    ls "$OUT"/per_scan/*_ctfb.json 2>/dev/null | wc -l | sed 's/$/ of 18 arms judged/' ;;
  stop)
    alive && { kill -TERM -- "-$(cat "$PIDF")"; echo "stopped pgid $(cat "$PIDF")"; rm -f "$PIDF"; } || echo "not running" ;;
  *) sed -n 2,7p "$0"; exit 2 ;;
esac
