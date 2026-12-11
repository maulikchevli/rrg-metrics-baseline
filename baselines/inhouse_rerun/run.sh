#!/usr/bin/env bash
# Fire-and-forget launcher for the missing in-house external baselines (MedGemma 1.5 4B, ClinFusion-8B, Reg2RG,
# AdaRAG-CT 8B + CT-RATE calibration rows + scoring). See README.md next to this file.
#
#   bash baselines/inhouse_rerun/run.sh start  [only <group|job-glob>...] [skip <group|job-glob>...]
#   bash baselines/inhouse_rerun/run.sh status [--all] [--no-live]
#   bash baselines/inhouse_rerun/run.sh stop
#   bash baselines/inhouse_rerun/run.sh dry    [only ...] [skip ...] [--no-check] [--no-preflight]
#   bash baselines/inhouse_rerun/run.sh preflight [only ...] [skip ...]
#
# groups: orientation medgemma clinfusion vista_zfix reg2rg adaragct scoring   (globs match job names, e.g. 'reg2rg.gen_inhouse.*')
# `start` runs preflight, refuses a second instance, then detaches the orchestrator (setsid nohup) and returns.
# Restarting after stop / crash / reboot resumes: every job has a done check and the runners resume per volume.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ORCH="$HERE/orchestrate.py"
PY="${IM_PYTHON:-$(command -v python3 || true)}"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "no python3 on PATH (set IM_PYTHON=/path/to/python3, stdlib only)"; exit 1; }
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH PYTHONHOME
WORK="$("$PY" "$ORCH" path work)" || { echo "cannot load $ORCH"; exit 1; }
LOGS="$WORK/logs"
cmd="${1:-help}"; [ $# -gt 0 ] && shift

case "$cmd" in
  start)
    if "$PY" "$ORCH" alive; then
      echo "already running (heartbeat fresh or lock held) -> bash $HERE/run.sh status | stop"; exit 1
    fi
    "$PY" "$ORCH" preflight "$@" || exit 1
    mkdir -p "$LOGS" || exit 1
    df -h "$WORK" 2>/dev/null | tail -1 | awk '{print "disk ("$6"): "$4" free"}'
    echo "starting orchestrator (log: $LOGS/orchestrator.log)"
    # own session = own process group; nohup + no tty: survives logout. Jobs get their own groups below it.
    setsid nohup "$PY" -u "$ORCH" run "$@" >>"$LOGS/orchestrator.log" 2>&1 </dev/null &
    if "$PY" "$ORCH" alive --wait=60; then
      echo "started: pgid $(cat "$WORK/orchestrator.pgid" 2>/dev/null) on $(hostname); launch $("$PY" -c \
        'import json,sys; print(json.load(open(sys.argv[1])).get("launch"))' "$WORK/heartbeat.json" 2>/dev/null)"
      echo "  status : bash $HERE/run.sh status"
      echo "  stop   : bash $HERE/run.sh stop      (start again to resume)"
      echo "  results: $WORK/RESULTS.md (refreshed by every scoring stage)"
    else
      echo "orchestrator did not come up; last log lines:"; tail -n 20 "$LOGS/orchestrator.log"; exit 1
    fi ;;
  status)    exec "$PY" "$ORCH" status "$@" ;;
  stop)      exec "$PY" "$ORCH" stop ;;
  dry)       exec "$PY" "$ORCH" dry "$@" ;;
  preflight) exec "$PY" "$ORCH" preflight "$@" ;;
  _run)      exec "$PY" -u "$ORCH" run "$@" ;;          # foreground (debugging)
  help|-h|--help) sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown command '$cmd'"; sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'; exit 1 ;;
esac
