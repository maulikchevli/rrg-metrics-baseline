#!/usr/bin/env bash
# =====================================================================================================================
# One fire-and-forget run on all four GPUs (2026-12-07): the text route with dev-fitted finding probes.
#   phase 1  CT-RATE, then in-house (run_devprobe4.sh, COHORT=all, no RadMatch); scoring on GPUs $GPUS_ALL
#   phase 2  RadMatch on the 3 new CT-RATE arms (template, prompted writer, trained writer), own OUT: text_route/dev_split_probes/radmatch
# `start` first stops a run of run_devprobe.sh / run_devprobe4.sh (they share run.pid). Finished stages are skipped,
# so `start` after a failure resumes.
#
#   bash text_route/dev_split_probes/run_all.sh start | status | stop          log: text_route/dev_split_probes/logs/master.log
#   GPUS_ALL=2,3 bash text_route/dev_split_probes/run_all.sh start              (default GPUS_ALL=2,3; writers on GPU_A/GPU_B, default 2,3)
# =====================================================================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R="$(cd "$HERE/../.." && pwd)"
LOG="$HERE/logs"; PIDF="$HERE/run_all.pid"; STEPF="$HERE/step"
PY_EVAL=/workspace/code/.venv/bin/python
RM="$R/evaluation/radmatch"
export GPUS_ALL="${GPUS_ALL:-2,3}"   # only 2 GPUs available (user, 2026-12-07 late); never GPU 0
say(){ echo "[$(date '+%F %T')] $*"; }

case "${1:-}" in
  start)
    mkdir -p "$LOG"
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "already running (pgid $(cat "$PIDF"))"; exit 1; fi
    nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU visible (is the driver loaded? nvidia-smi must work): run this on the GPU host" >&2; exit 1; }
    if [ -f "$HERE/run.pid" ] && kill -0 "$(cat "$HERE/run.pid")" 2>/dev/null; then
      echo "stopping the earlier run (pgid $(cat "$HERE/run.pid"))"; bash "$HERE/run_devprobe.sh" stop >/dev/null 2>&1; sleep 5
    fi
    setsid nohup bash "$0" _main >> "$LOG/master.log" 2>&1 < /dev/null &
    echo $! > "$PIDF"
    echo "started (pgid $!): CT-RATE, then in-house, then RadMatch; scoring and RadMatch on GPUs $GPUS_ALL"
    echo "status: bash $0 status    stop: bash $0 stop    log: $LOG/master.log"; exit 0 ;;
  status)
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "run_all: running (pgid $(cat "$PIDF"))"
    else echo "run_all: not running"; fi
    bash "$HERE/run_devprobe4.sh" status | grep -v '^running\|^not running'; exit 0 ;;
  stop)
    if [ -f "$PIDF" ]; then kill -TERM -- "-$(cat "$PIDF")" 2>/dev/null; sleep 3; kill -KILL -- "-$(cat "$PIDF")" 2>/dev/null; fi
    bash "$HERE/run_devprobe4.sh" stop >/dev/null 2>&1                       # also ends the prompted writer's vLLM server
    OUT="$HERE/radmatch" bash "$RM/run_radmatch.sh" stop >/dev/null 2>&1     # and RadMatch's judge servers, if running
    rm -f "$PIDF"; echo stopped > "$STEPF"; echo stopped; exit 0 ;;
  _main) ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac

cd "$HERE"
say "=== run_all start: phase 1 = CT-RATE + in-house (no RadMatch), phase 2 = RadMatch; scoring/RadMatch GPUs $GPUS_ALL"
COHORT=all RADMATCH=0 bash "$HERE/run_devprobe4.sh" _main
rc=$?
if [ $rc -ne 0 ] || ! grep -q '^done' "$STEPF"; then
  say "!! phase 1 stopped (exit $rc, step: $(cat "$STEPF")): see the lines above; start again to resume"; rm -f "$PIDF"; exit 1
fi

say "=== phase 2: RadMatch on the 3 new CT-RATE arms (GPUs $GPUS_ALL)"
echo "ct 7 radmatch (run_all)" > "$STEPF"
mkdir -p radmatch/logs   # run_radmatch.sh makes its logs/ only in "start"; we call _main directly
"$PY_EVAL" radmatch_inputs.py radmatch/inputs.jsonl \
  "Sym. template (dev probe)=$R/runs/external_baselines/ctrate/sym_raw_devprobe/reports.csv" \
  "Sym. prompted writer (dev probe)=$R/runs/external_baselines/ctrate/sym_prompt_2b_devprobe/reports.csv" \
  "Sym. trained writer (dev probe)=$R/runs/external_baselines/ctrate/sym_lora2b_clf_n22914_devprobe/reports.csv" \
  || { say "!! radmatch inputs"; rm -f "$PIDF"; exit 1; }
OUT="$HERE/radmatch" INPUTS="$HERE/radmatch/inputs.jsonl" GPUS="$GPUS_ALL" SCOPE=obs+control PORT0=18400 \
  bash "$RM/run_radmatch.sh" _main >> "$LOG/radmatch.log" 2>&1 || { say "!! radmatch (see $LOG/radmatch.log)"; rm -f "$PIDF"; exit 1; }
"$PY_EVAL" "$RM/score_radmatch.py" --inputs "$HERE/radmatch/inputs.jsonl" --run "$HERE/radmatch" --scope obs+control \
  >> "$LOG/radmatch.log" 2>&1 || say "!! score_radmatch (judgements are complete; score by hand)"
echo "done (CT-RATE + in-house + RadMatch)" > "$STEPF"
say "=== run_all: all done"
rm -f "$PIDF"
