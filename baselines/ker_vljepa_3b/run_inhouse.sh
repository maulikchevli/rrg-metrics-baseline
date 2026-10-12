#!/usr/bin/env bash
# Ker-VLJEPA-3B zero-shot on the in-house test cohort (2,953 volumes, common/cohort.py; infer_inhouse.py = infer.py with the
# cohort's volumes, reordered to the CT-RATE voxel order L,P,S), then inhouse_post.sh (German RATE-87, ...).
#   bash run_inhouse.sh start|status|stop          env: GPUS="0 1 2 3" (default), PER_GPU=4 (jobs per GPU, ~8 GiB each)
#   ARM=ker_vljepa_3b_size224 KER_SIZE=224 bash run_inhouse.sh ...   224 px slices (what the model was trained on)
# start: waits until the GPUs use <3 GB (after 30 min it goes with the free ones), runs GPUs x PER_GPU shards (finished
#   volumes are skipped, so a restart resumes), merges -> runs/external_baselines/inhouse/ker_vljepa_3b/{reports,rate_arm}.csv,
#   one more round if volumes failed, then inhouse_post.sh.   Logs: runs/external_baselines/logs/inhouse/ker_vljepa_3b/
# stop: kills only this launcher's process group (pid file, never by pattern).
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; EB="$(cd "$D/.." && pwd)"; R="$(cd "$EB/.." && pwd)"
ARM=${ARM:-ker_vljepa_3b}; export ARM; OUT="$R/runs/external_baselines/inhouse/$ARM"; SL="$R/runs/external_baselines/logs/inhouse/$ARM"
PIDF="$OUT/run.pid"; LOG="$SL/driver.log"; GPUS=(${GPUS:-0 1 2 3}); PER_GPU=${PER_GPU:-4}; TOTAL=2953
alive(){ [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
say(){ echo "[$(date '+%F %T')] $*"; }
ndone(){ python3 - "$OUT/parts" <<'EOF'
import csv, sys
from pathlib import Path
csv.field_size_limit(10 ** 9)
print(len({r["VolumeName"] for p in Path(sys.argv[1]).glob("*.csv") for r in csv.DictReader(open(p, encoding="utf-8"))
           if r["generated_report"].strip()}))
EOF
}
free_gpus(){ nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits 2>/dev/null |
  awk -F', *' -v want=" ${GPUS[*]} " 'index(want, " " $1 " ") && $2 < 3000 {printf "%s ", $1}'; }
mkdir -p "$OUT/parts" "$SL"
case "${1:-}" in
  start)
    alive && { echo "already running (pgid $(cat "$PIDF")); log $LOG"; exit 0; }
    GPUS="${GPUS[*]}" PER_GPU="$PER_GPU" setsid nohup bash "$0" _driver >>"$LOG" 2>&1 </dev/null &
    sleep 2; echo "started; log $LOG"; tail -n 2 "$LOG" ;;
  _driver)
    echo $$ >"$PIDF"
    say "waiting for GPUs ${GPUS[*]} to use <3 GB"
    t0=$(date +%s)
    while :; do
      free=($(free_gpus))
      [ ${#free[@]} -eq ${#GPUS[@]} ] && break
      [ ${#free[@]} -ge 1 ] && [ $(($(date +%s) - t0)) -ge 1800 ] && break
      sleep 60
    done
    for round in 1 2; do                                  # round 2 only redoes volumes that failed in round 1
      n=$((${#free[@]} * PER_GPU)); pids=()
      say "round $round: $n jobs on GPUs ${free[*]} ($(ndone)/$TOTAL volumes already done)"
      for ((i = 0; i < n; i++)); do
        g=${free[$((i % ${#free[@]}))]}
        ( source "$D/env.sh"; export CUDA_VISIBLE_DEVICES="$g" CUDA_DEVICE_ORDER=PCI_BUS_ID
          exec "$PY" -u "$D/infer_inhouse.py" --shard "$i/$n" --out-dir "$OUT" ) >>"$SL/shard$i.log" 2>&1 &
        pids+=($!); sleep 10                              # stagger model loading
      done
      for p in "${pids[@]}"; do wait "$p"; done
      (cd "$EB" && /usr/bin/python3 -m common.cohort --merge inhouse "$OUT")
      m=$(ndone); say "round $round done: $m/$TOTAL volumes"
      [ "$m" -ge "$TOTAL" ] && break
    done
    bash "$D/inhouse_post.sh"
    say "all done"
    rm -f "$PIDF" ;;
  status)
    alive && echo "running (pgid $(cat "$PIDF"))" || echo "not running"
    tail -n 4 "$LOG" 2>/dev/null
    echo "$(ndone)/$TOTAL volumes generated"
    for f in "$SL"/shard*.log; do [ -f "$f" ] && echo "$(basename "$f" .log): $(grep -aE '^\[20' "$f" | tail -n 1 | cut -c1-150)"; done
    [ -f "$SL/post.log" ] && tail -n 3 "$SL/post.log" ;;
  stop)
    alive && { kill -TERM -- "-$(cat "$PIDF")"; echo "stopped pgid $(cat "$PIDF")"; rm -f "$PIDF"; } || echo "not running" ;;
  *) sed -n 2,8p "$0"; exit 2 ;;
esac
