#!/usr/bin/env bash
# Fire-and-forget: in-house imaging-arm orientation-fix re-run (orchestrate_imaging.py; see README.md).
#   bash image_route/inhouse/run_imaging_ofix.sh start | status | stop        (restart resumes: every job has a done-check)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=python
LOGD="$HERE/logs"; PIDF="$LOGD/orchestrator.pid"; mkdir -p "$LOGD"
running(){ [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
case "${1:-status}" in
  start)
    running && { echo "already running (pid $(cat "$PIDF"))"; exit 1; }
    setsid nohup "$PY" -u "$HERE/orchestrate_imaging.py" >>"$LOGD/orchestrator.log" 2>&1 </dev/null &
    echo $! >"$PIDF"; sleep 3
    running || { echo "failed to start:"; tail -5 "$LOGD/orchestrator.log"; exit 1; }
    echo "started (pid $(cat "$PIDF")); log: $LOGD/orchestrator.log"
    echo "status: bash $HERE/run_imaging_ofix.sh status" ;;
  status)
    running && echo "orchestrator: RUNNING (pid $(cat "$PIDF"))" || echo "orchestrator: not running"
    "$PY" - "$HERE/state.json" <<'PYEOF'
import collections, json, sys
try:
    s = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(print("no state yet"))
print("jobs:", dict(collections.Counter(v["state"] for v in s.values())))
for k, v in s.items():
    if v["state"] in ("running", "failed"):
        print(f"  {v['state']:8s} {k:20s} gpus={v['alloc']} since {v['start']}")
PYEOF
    tail -n 5 "$LOGD/orchestrator.log" 2>/dev/null
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null ;;
  stop)
    running && { kill -TERM -- -"$(cat "$PIDF")"; echo "stopped orchestrator + its jobs (process group $(cat "$PIDF"))"; } \
      || echo "not running" ;;
  *) echo "usage: $0 start|status|stop"; exit 1 ;;
esac
