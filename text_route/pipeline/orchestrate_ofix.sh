#!/usr/bin/env bash
# Fire-and-forget overnight run: every VISTA symbolic arm re-run on orientation-fixed worksheets + all scoring
# (CI metrics, CTFB, German RATE-87 + CTFB, measurement, localization), on all 4 GPUs. Resumable.
#
#   bash /workspace/code/text_route/pipeline/orchestrate_ofix.sh          # launch
#   bash .../orchestrate_ofix.sh status                                                          # job table
#   bash .../orchestrate_ofix.sh stop
# Log: runs/symbolic_ofix/logs/orchestrator.log (one log per job next to it). Registry of outputs: runs/symbolic_ofix/index.json
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)/runs/symbolic_ofix"; LOG="$ROOT/logs"
PY=python
mkdir -p "$LOG"
case "${1:-}" in
  status)
    tail -n 15 "$LOG/orchestrator.log"
    python3 - "$ROOT/orchestrator_state.json" <<'EOF'
import json, sys, collections
st = json.load(open(sys.argv[1]))
c = collections.Counter(v["state"] for v in st.values())
print("\n" + "  ".join(f"{k}={v}" for k, v in sorted(c.items())))
for n, v in st.items():
    if v["state"] in ("running", "failed"):
        print(f"  {v['state']:8s} {n:40s} gpus={v['alloc']} since {v['start']}")
EOF
    exit 0 ;;
  stop)
    pkill -f "symbolic_loc/orchestrate_ofix.py"
    # every job runs in its own session (pgid = its pid, saved in the state file): kill each running job's whole tree
    # -- a pattern kill misses e.g. the RATE client and its sglang judge -- if the group is still one of our jobs
    python3 -c 'import json,sys; [print(v["pgid"]) for v in json.load(open(sys.argv[1])).values() if v.get("state") == "running" and v.get("pgid")]' \
      "$ROOT/orchestrator_state.json" 2>/dev/null | while read -r g; do
      pgrep -g "$g" -f ofix_lib.sh > /dev/null && kill -TERM -- "-$g" && echo "killed job group $g"
    done
    for p in "symbolic_loc/rebuild_records.py" "train/train_lora.py --model Qwen/Qwen3.5-2B-Base" "eval_lora_gate.py --base Qwen/Qwen3.5-2B-Base" \
             "symbolic/gen_german.py" "served-model-name qwen2b_ofix" "score_ctfb.py .*symbolic_ofix" "score_inhouse_arms.py .*symbolic_ofix" \
             "score_csv_arms.py .*symbolic_ofix" "port 82[0-9][0-9] --gpu-memory-utilization"; do pkill -f "$p"; done
    echo "stopped (relaunch resumes: every job has a done-check)"; exit 0 ;;
  --foreground)
    exec "$PY" -u "$HERE/orchestrate_ofix.py" ;;
  *)
    if pgrep -f "symbolic_loc/orchestrate_ofix.py" > /dev/null; then echo "already running"; exit 1; fi
    setsid nohup bash "$0" --foreground >> "$LOG/orchestrator.log" 2>&1 < /dev/null &
    echo "started (pid $!). Log: tail -f $LOG/orchestrator.log   status: bash $0 status"; exit 0 ;;
esac
