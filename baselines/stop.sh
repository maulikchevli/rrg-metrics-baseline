#!/usr/bin/env bash
# Stop the scheduler and every running baseline job. Resume-safe: re-running
# launch_ctrate.sh skips volumes that already have a report.
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGS="$(dirname "$BASE")/runs/external_baselines/logs"
pid=$(cat "$LOGS/scheduler.pid" 2>/dev/null)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
  kill "$pid" && echo "stopped scheduler (pid $pid)"
fi
pkill -f "$BASE/launch_ctrate.sh --foreground" 2>/dev/null
# each job runs in its own process group (pgid = pid listed in running.pids)
while IFS=$'\t' read -r pgid job; do
  [ -n "$pgid" ] && kill -TERM -- "-$pgid" 2>/dev/null && echo "stopped $job (pgid $pgid)"
done < "$LOGS/running.pids" 2>/dev/null
sleep 10
while IFS=$'\t' read -r pgid job; do
  [ -n "$pgid" ] && kill -KILL -- "-$pgid" 2>/dev/null && echo "killed $job (pgid $pgid)"
done < "$LOGS/running.pids" 2>/dev/null
: > "$LOGS/running.pids" 2>/dev/null
true
