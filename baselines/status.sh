#!/usr/bin/env bash
# Progress of the external-baseline CT-RATE runs:  bash baselines/status.sh
BASE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$BASE")"
RES="$REPO/runs/external_baselines/ctrate"
LOGS="$REPO/runs/external_baselines/logs"
ARMS=${ARMS:-"medgemma15_4b btb3d reg2rg clinfusion_8b astra ct_agrg reg2rg_authors"}

pid=$(cat "$LOGS/scheduler.pid" 2>/dev/null)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "scheduler: running (pid $pid)"; else echo "scheduler: not running"; fi
printf "%-15s %9s  %s\n" arm reports "latest log line"
for a in ${ARMS//,/ }; do
  n=$(python3 - "$RES/$a" <<'PY'
import csv, glob, sys
done = set()
for p in glob.glob(sys.argv[1] + "/parts/*.csv"):
    with open(p, newline="") as f:
        done |= {r["VolumeName"] for r in csv.DictReader(f)}
print(len(done))
PY
)
  last=$(ls -t "$LOGS/$a"/*.log 2>/dev/null | head -1)
  line=""
  [ -n "$last" ] && line="$(basename "$last" .log): $(grep -v '^\s*$' "$last" | tail -1 | cut -c1-90)"
  printf "%-15s %4s/1564  %s\n" "$a" "$n" "${line:-<not started>}"
done
if [ -s "$LOGS/running.pids" ] && [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
  echo; echo "running jobs:"; sed 's/^/  pgid /' "$LOGS/running.pids"
fi
[ -f "$LOGS/summary.tsv" ] && { echo; column -t -s $'\t' "$LOGS/summary.tsv" | tail -30; }
gpu=$(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null) \
  && { echo; echo "GPUs (index, used, total, util):"; echo "$gpu" | sed 's/^/  /'; }
exit 0
