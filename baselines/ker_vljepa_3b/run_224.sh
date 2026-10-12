#!/usr/bin/env bash
# Ker-VLJEPA-3B with 224 px slices (the size the model was trained on; size test in infer_size.py) on both cohorts at once,
# then scoring. Arm ker_vljepa_3b_size224:
#   CT-RATE 1,564 (infer_size.py; reuses the 128 volumes of the size test) -> runs/external_baselines/ctrate/<arm>
#   in-house 2,953 (infer_inhouse.py, reoriented to L,P,S)                     -> runs/external_baselines/inhouse/<arm>
#   scoring after both are generated: in-house German RATE-87 (inhouse_post.sh, judge GPU 0) | CT-RATE CPU metrics
#   (score_csv_arms.py -> ci/scores/ci_kervljepa224) + localization (-> ci/scores/loc_kervljepa224) | CT-RATE CTFB
#   judges on GPUs 1-3 (run_ctfb_isolated.sh -> ci/ctfb_kervljepa224). Shared combined JSONs are never rewritten.
#   bash run_224.sh start|status|stop       env: PER_GPU_CT=2 PER_GPU_INHOUSE=4 (jobs per GPU, ~8 GiB each)
# Logs: runs/external_baselines/logs/ker_vljepa_3b_size224/   stop kills only this launcher's process group.
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; EB="$(cd "$D/.." && pwd)"; R="$(cd "$EB/.." && pwd)"
ARM=ker_vljepa_3b_size224; CT_OUT="$R/runs/external_baselines/ctrate/$ARM"; INHOUSE_OUT="$R/runs/external_baselines/inhouse/$ARM"
SL="$R/runs/external_baselines/logs/$ARM"; PIDF="$SL/run.pid"; LOG="$SL/driver.log"; SC="$R/evaluation/scores"
PER_GPU_CT=${PER_GPU_CT:-2}; PER_GPU_INHOUSE=${PER_GPU_INHOUSE:-4}; GPUS=(0 1 2 3)
alive(){ [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
say(){ echo "[$(date '+%F %T')] $*"; }
ndone(){ python3 - "$1/parts" <<'EOF'
import csv, sys
from pathlib import Path
csv.field_size_limit(10 ** 9)
print(len({r["VolumeName"] for p in Path(sys.argv[1]).glob("*.csv") for r in csv.DictReader(open(p, encoding="utf-8"))
           if r["generated_report"].strip()}))
EOF
}
mkdir -p "$SL" "$CT_OUT/parts" "$INHOUSE_OUT/parts"
case "${1:-}" in
  start)
    alive && { echo "already running (pgid $(cat "$PIDF")); log $LOG"; exit 0; }
    setsid nohup bash "$0" _driver >>"$LOG" 2>&1 </dev/null &
    sleep 2; echo "started; log $LOG"; tail -n 2 "$LOG" ;;
  _driver)
    echo $$ >"$PIDF"
    for round in 1 2; do                                  # round 2 only redoes volumes that failed in round 1
      ct=$(ndone "$CT_OUT"); inhouse=$(ndone "$INHOUSE_OUT")
      [ "$ct" -ge 1564 ] && [ "$inhouse" -ge 2953 ] && break
      nc=$((${#GPUS[@]} * PER_GPU_CT)); nm=$((${#GPUS[@]} * PER_GPU_INHOUSE)); pids=()
      say "round $round: CT-RATE $ct/1564 done, $nc jobs | in-house $inhouse/2953 done, $nm jobs"
      for ((i = 0; i < nc; i++)); do
        ( source "$D/env.sh"; export CUDA_VISIBLE_DEVICES="${GPUS[$((i % 4))]}" CUDA_DEVICE_ORDER=PCI_BUS_ID KER_SIZE=224 \
            KER_VOLS="$EB/ctrate_val_1564.txt"
          exec "$PY" -u "$D/infer_size.py" --shard "$i/$nc" --out-dir "$CT_OUT" ) >>"$SL/ct_s$i.log" 2>&1 &
        pids+=($!); sleep 5
      done
      for ((i = 0; i < nm; i++)); do
        ( source "$D/env.sh"; export CUDA_VISIBLE_DEVICES="${GPUS[$((i % 4))]}" CUDA_DEVICE_ORDER=PCI_BUS_ID KER_SIZE=224
          exec "$PY" -u "$D/infer_inhouse.py" --shard "$i/$nm" --out-dir "$INHOUSE_OUT" ) >>"$SL/inhouse_s$i.log" 2>&1 &
        pids+=($!); sleep 5
      done
      for p in "${pids[@]}"; do wait "$p"; done
      python3 "$EB/common/ctrate.py" --merge "$CT_OUT"
      (cd "$EB" && python3 -m common.cohort --merge inhouse "$INHOUSE_OUT")
    done
    say "generated: CT-RATE $(ndone "$CT_OUT")/1564, in-house $(ndone "$INHOUSE_OUT")/2953; scoring"
    ARM="$ARM" JUDGE_GPU=0 bash "$D/inhouse_post.sh" & p_rate=$!
    PY="$R/.venv/bin/python"; CSV="$CT_OUT/reports.csv"
    export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
    "$PY" -u "$SC/score_csv_arms.py" "$SC/ci_kervljepa224" "$ARM=$CSV" >"$SL/score_csv.log" 2>&1 & p_csv=$!
    "$PY" -u "$SC/loc/score_loc.py" --datasets ctrate --only-extra --extra "ctrate:$ARM=$CSV" --workers 8 \
      --out "$SC/loc_kervljepa224" >"$SL/score_loc.log" 2>&1 & p_loc=$!
    CTFB_OUT="$R/runs/external_baselines/ci/ctfb_kervljepa224" GPUS=1,2,3 GPU_MEM_UTIL=0.85 PORT0=8400 ARMS="$ARM" \
      bash "$D/run_ctfb_isolated.sh" --foreground >"$SL/score_ctfb.log" 2>&1
    say "CTFB exit $?"
    wait "$p_csv"; say "CPU metrics exit $?"; wait "$p_loc"; say "localization exit $?"; wait "$p_rate"; say "in-house RATE stage exit $?"
    "$PY" - "$R" "$ARM" <<'EOF'
import csv, json, sys
from pathlib import Path
R, arm = Path(sys.argv[1]), sys.argv[2]
def pts(d, pre=""):
    if isinstance(d, dict):
        if "point" in d:
            yield pre, d["point"]; return
        for k, v in d.items():
            yield from pts(v, f"{pre}.{k}" if pre else k)
for d in ("evaluation/scores/ci_kervljepa224/bootstrap", "runs/external_baselines/ci/ctfb_kervljepa224/bootstrap",
          "evaluation/scores/loc_kervljepa224/bootstrap"):
    for f in sorted((R / d).glob("*.json")):
        j = json.load(open(f))
        j = j.get(arm) or j.get("ctrate", {}).get(arm) if isinstance(j, dict) else None
        if j:
            print(f.name, " ".join(f"{k}={v:.4g}" for k, v in list(pts(j))[:24] if isinstance(v, (int, float))))
r = Path(f"/workspace/code/evaluation/inhouse_rate/rate_out/rate_{arm}/{arm}.json")
print("in-house RATE:", r.read_text()[:300] if r.exists() else "n/a (see logs/inhouse/<arm>/rate.log)")
EOF
    say "all done"; rm -f "$PIDF" ;;
  status)
    alive && echo "running (pgid $(cat "$PIDF"))" || echo "not running"
    tail -n 4 "$LOG" 2>/dev/null
    echo "CT-RATE $(ndone "$CT_OUT")/1564 | in-house $(ndone "$INHOUSE_OUT")/2953 volumes generated"
    for s in csv loc ctfb; do [ -f "$SL/score_$s.log" ] && echo "score_$s: $(tail -n 1 "$SL/score_$s.log" | cut -c1-150)"; done
    [ -f "$R/runs/external_baselines/logs/inhouse/$ARM/post.log" ] && tail -n 2 "$R/runs/external_baselines/logs/inhouse/$ARM/post.log" ;;
  stop)
    alive && { kill -TERM -- "-$(cat "$PIDF")"; echo "stopped pgid $(cat "$PIDF")"; rm -f "$PIDF"; } || echo "not running" ;;
  *) sed -n 2,11p "$0"; exit 2 ;;
esac
