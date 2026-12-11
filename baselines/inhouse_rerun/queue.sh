#!/usr/bin/env bash
# Unattended relaunch queue for the inhouse_rerun launcher (phase 2 of the orientation re-runs, 2026-11-24).
#
#   bash baselines/inhouse_rerun/queue.sh start [HOURS]   detach a waiter (default 16 h), returns at once
#   bash baselines/inhouse_rerun/queue.sh status          waiter alive? + its log tail
#   bash baselines/inhouse_rerun/queue.sh stop            stop the waiter (a running orchestrator is untouched)
#
# The waiter polls every 60 s. Whenever NO orchestrator is alive and the file $WORK/queue/READY exists, it moves
# READY to queue/launched/<time>.args and runs `run.sh start <args>`, where <args> are the whitespace-separated
# tokens in READY (e.g. `only zfix2_seg zfix2_img scoring.summary`). Tokens are checked against [A-Za-z0-9_.*@-]+;
# any other token rejects that READY file. A start that fails (preflight) is logged; the waiter then waits for the
# next READY. A file $WORK/queue/STOP makes it run `run.sh stop` first (the launch resumes on the next READY). So the
# current launch finishes (or is stopped) first, and each later READY (written by the session preparing the
# next jobs) starts or resumes a launch. The waiter exits after HOURS. It runs nothing but `run.sh start` / `stop`.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${IM_PYTHON:-$(command -v python3 || true)}"
[ -n "$PY" ] && [ -x "$PY" ] || { echo "no python3 on PATH"; exit 1; }
unset PYTHONPATH PYTHONHOME
WORK="$("$PY" "$HERE/orchestrate.py" path work)" || { echo "cannot load orchestrate.py"; exit 1; }
Q="$WORK/queue"; LOG="$WORK/logs/queue.log"; PID="$Q/waiter.pid"
mkdir -p "$Q/launched" "$WORK/logs"
ts() { date '+%Y-%m-%d %H:%M:%S'; }
alive_waiter() { [ -s "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; }

case "${1:-help}" in
  start)
    alive_waiter && { echo "waiter already running (pid $(cat "$PID")); log: $LOG"; exit 1; }
    H="${2:-16}"; [[ "$H" =~ ^[0-9]+$ ]] || { echo "HOURS must be an integer"; exit 1; }
    setsid nohup bash "$HERE/queue.sh" _wait "$H" >>"$LOG" 2>&1 </dev/null &
    sleep 2
    alive_waiter && echo "waiter started: pid $(cat "$PID"), exits after $H h; log: $LOG" \
                 || { echo "waiter did not start:"; tail -5 "$LOG"; exit 1; } ;;
  status)
    alive_waiter && echo "waiter ALIVE pid $(cat "$PID")" || echo "waiter not running"
    ls -1 "$Q/launched" 2>/dev/null | tail -5 | sed 's/^/  launched: /'
    [ -e "$Q/READY" ] && echo "  pending READY: $(tr '\n' ' ' <"$Q/READY")"
    tail -n 8 "$LOG" 2>/dev/null | sed 's/^/  | /' ;;
  stop)
    alive_waiter && { kill "$(cat "$PID")" && echo "waiter stopped"; } || echo "waiter not running"
    rm -f "$PID" ;;
  _wait)
    echo $$ >"$PID"
    end=$(( $(date +%s) + ${2:-16} * 3600 ))
    echo "[$(ts)] waiter up (pid $$, host $(hostname)); exits at $(date -d @$end '+%Y-%m-%d %H:%M')"
    while [ "$(date +%s)" -lt "$end" ]; do
      if [ -e "$Q/STOP" ]; then      # stop the running launch (e.g. to restart it with a larger selection; jobs resume)
        mv "$Q/STOP" "$Q/launched/$(date '+%Y%m%d-%H%M%S').stop"
        echo "[$(ts)] STOP requested: run.sh stop"
        bash "$HERE/run.sh" stop >>"$LOG" 2>&1; echo "[$(ts)] stop returned $?"
      fi
      if [ -e "$Q/READY" ] && ! "$PY" "$HERE/orchestrate.py" alive; then
        stamp="$(date '+%Y%m%d-%H%M%S')"
        mv "$Q/READY" "$Q/launched/$stamp.args"
        read -r -a A < <(tr '\n' ' ' <"$Q/launched/$stamp.args")
        bad=0; for t in "${A[@]}"; do [[ "$t" =~ ^[A-Za-z0-9_.*@-]+$ ]] || bad=1; done
        if [ "$bad" = 1 ] || [ "${#A[@]}" = 0 ]; then
          echo "[$(ts)] REJECTED READY ($stamp): bad or empty tokens: ${A[*]}"; mv "$Q/launched/$stamp.args" "$Q/launched/$stamp.rejected"
        else
          echo "[$(ts)] launching: run.sh start ${A[*]}"
          if bash "$HERE/run.sh" start "${A[@]}" >>"$LOG" 2>&1; then
            echo "[$(ts)] launch $stamp started"
          else
            echo "[$(ts)] launch $stamp FAILED to start (see above); waiting for the next READY"
            mv "$Q/launched/$stamp.args" "$Q/launched/$stamp.failed"
          fi
        fi
      fi
      sleep 60
    done
    echo "[$(ts)] waiter exits (time limit)"; rm -f "$PID" ;;
  *) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//' ;;
esac
