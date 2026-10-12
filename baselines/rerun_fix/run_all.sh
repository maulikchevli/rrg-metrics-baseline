#!/usr/bin/env bash
# Re-runs after the 2026-10-12 baseline audit: one model per GPU, Ker-VLJEPA 224 px jobs wherever memory is left, then scoring.
#   GPU0  NV-Reason-CT CT-RATE, orientation fixed (nvreason_gen_fixed.py), thinking on, 2,048 tokens -> ctrate/nvreason_ct_fix
#   GPU1  CT-CHAT CT-RATE, HU fixed (ct_chat_hu.py: intercept 0), encode + generate                -> ctrate/ct_chat_fix
#   GPU2  MedARC in-house, slices reordered to L,P,S (medarc/infer_inhouse_reoriented.py)               -> inhouse/medarc_fix
#   GPU3  ClinFusion-8B CT-RATE, seed + crc32(VolumeName) per volume                                -> ctrate/clinfusion_8b_fix
#   any   Ker-VLJEPA-3B, 224 px slices, CT-RATE + in-house (infer_size.py / infer_inhouse.py)          -> {ctrate,inhouse}/ker_vljepa_3b_size224
#   Each GPU job starts once a GPU has enough free memory (one start per minute, so the previous one has loaded).
# Scoring (new dirs only): CT-RATE classification/lexical/measurement/CRG (ci/scores/ci_fix1012$T) + localization
# (ci/scores/loc_fix1012$T) on CPU; in-house German RATE-87 (run_german_f1.sh, GPUs 0-3); CT-RATE CTFB (ci/ctfb_fix1012$T) and
# in-house measurement / RATE-87 / German CTFB / CRG (ci/scores/inhouse_fix1012$T), each with judges on GPUs 0-3 (judged.sh).
#   bash run_all.sh start|status|stop       DRY=1 bash run_all.sh _driver   prints the jobs instead of running them
# Logs: runs/external_baselines/logs/rerun_fix/
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; EB="$(cd "$D/.." && pwd)"; R="$(cd "$EB/.." && pwd)"
CT="$R/runs/external_baselines/ctrate"; INHOUSE="$R/runs/external_baselines/inhouse"; SC="$R/evaluation/scores"
TAG=${TAG:-}; T=${TAG:+_$TAG}                              # TAG: several launcher instances at once (own pid/log/score dirs)
SL="$R/runs/external_baselines/logs/rerun_fix"; PIDF="$SL/run$T.pid"; LOG="$SL/driver$T.log"
LX=/workspace/third_party/probe_bench; EV=/workspace/code/runs/legacy_eval
CK=/workspace/checkpoints; RATE_DIR=/workspace/code/evaluation/inhouse_rate
VOLS="$EB/ctrate_val_1564.txt"; J=ker_vljepa_3b_size224; DRY=${DRY:-0}
ARMS=" ${ARMS:-nv ctchat} "                               # nv ctchat clin medarc jepa|jepact|jepa_inhouse
has(){ [[ "$ARMS" == *" $1 "* ]]; }
jct_on(){ has jepa || has jepact; }; jinhouse_on(){ has jepa || has jepa_inhouse; }   # Ker-VLJEPA 224 px: CT-RATE / in-house half
mkdir -p "$SL/mpl" "$CT/ct_chat_fix" "$CT/nvreason_ct_fix/raw"
alive(){ [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
say(){ echo "[$(date '+%F %T')] $*"; }
ndone(){ python3 - "$1" <<'EOF'
import csv, glob, json, sys
csv.field_size_limit(10 ** 9)
d = sys.argv[1]
ids = {r["VolumeName"] for p in glob.glob(f"{d}/parts/*.csv") for r in csv.DictReader(open(p, encoding="utf-8"))
       if r["generated_report"].strip()}
ids |= {json.loads(l)["id"] for p in glob.glob(f"{d}/raw/shards/*.jsonl") for l in open(p) if l.strip()}
if not glob.glob(f"{d}/parts/*.csv") and not glob.glob(f"{d}/raw/shards/*.jsonl") and glob.glob(f"{d}/reports.csv"):
    ids = {r["VolumeName"] for r in csv.DictReader(open(f"{d}/reports.csv", encoding="utf-8")) if r["generated_report"].strip()}
print(len(ids))
EOF
}
# --- one function per job; $1 = GPU ---------------------------------------------------------------------------------
nv(){ cd "$LX" && CUDA_VISIBLE_DEVICES=$1 MPLCONFIGDIR="$SL/mpl" exec .venv/bin/python -u "$D/nvreason_gen_fixed.py" \
  --config-path "$LX/configs/report" --config-name nvreasonct_report_ctrate_think "++shard=$2" "++num_shards=$3" ++max_new_tokens=2048 \
  "++output_dir=$CT/nvreason_ct_fix/raw"; }
ctchat(){ cd "$EV" && export CUDA_VISIBLE_DEVICES=$1 MPLCONFIGDIR="$SL/mpl" && \
  .venv/bin/python -u "$D/ct_chat_hu.py" encode --data-dir /workspace/data/ct_rate/validation \
    --reports-csv "$CT/ct_chat_fix/val_reports_1564.csv" --encoder-ckpt "$CK/clip_visual_encoder.pth" \
    --output-dir "$CT/ct_chat_fix/embeddings" --device cuda:0 --num-workers 8 && \
  exec .venv/bin/python -u "$D/ct_chat_hu.py" generate --embeddings-dir "$CT/ct_chat_fix/embeddings" \
    --reports-csv "$CT/ct_chat_fix/val_reports_1564.csv" --model-path "$CK/models/CT-CHAT/llama_3.1_8b" \
    --model-base "$CK/Meta-Llama-3.1-8B-Instruct" --output-csv "$CT/ct_chat_fix/reports.csv" --device cuda:0 --batch-size 4; }
medarc(){ cd "$EB" && source medarc/env.sh && export CUDA_VISIBLE_DEVICES=$1 CUDA_DEVICE_ORDER=PCI_BUS_ID && \
  exec "$PY" -u medarc/infer_inhouse_reoriented.py --cohort inhouse --shard "$2/$3" --out-dir "$INHOUSE/medarc_fix"; }
clin(){ CLINFUSION_SEED_PER_VOLUME=1 exec bash "$EB/clinfusion_8b/run.sh" infer "$1" --shard "$2/$3" --max-new-tokens 1024 \
  --out-dir "$CT/clinfusion_8b_fix"; }     # 1,024 tokens: the paper scores the first 200 words; only cuts loop tails
jct(){ source "$EB/ker_vljepa_3b/env.sh"; export CUDA_VISIBLE_DEVICES=$1 CUDA_DEVICE_ORDER=PCI_BUS_ID KER_SIZE=224 KER_VOLS="$VOLS"
  exec "$PY" -u "$EB/ker_vljepa_3b/infer_size.py" --shard "$2/$3" --out-dir "$CT/$J"; }
j_inhouse(){ source "$EB/ker_vljepa_3b/env.sh"; export CUDA_VISIBLE_DEVICES=$1 CUDA_DEVICE_ORDER=PCI_BUS_ID KER_SIZE=224
  exec "$PY" -u "$EB/ker_vljepa_3b/infer_inhouse.py" --shard "$2/$3" --out-dir "$INHOUSE/$J"; }
# launch <gpu|any> <GB> <log> <fn> [args]: start fn <gpu> [args] once that GPU (or any GPU) has GB free; one start per minute
launch(){
  local want=$1 need=$2 log=$3; shift 3
  if [ "$DRY" = 1 ]; then echo "  [dry] gpu=$want need=${need}GB log=$(basename "$log"): $*"; return; fi
  (
    exec 9>>"$SL/start.lock"
    while :; do
      flock 9
      g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits 2>/dev/null |
          awk -F', *' -v w="$want" -v n=$((need * 1024)) '(w == "any" || $1 == w) && $2 >= n && $2 > m {m = $2; g = $1}
                                                        END {if (g != "") print g}')   # the emptiest GPU that fits
      if [ -n "$g" ]; then
        fn=$1; shift
        "$fn" "$g" "$@" 9>&- >>"$log" 2>&1 & c=$!
        sleep 60; flock -u 9; wait "$c"; exit $?
      fi
      flock -u 9; sleep 60
    done
  ) &
  pids+=($!)
}
gen_round(){
  pids=()
  local cg=(3) i; has medarc || cg=(2 3 1)                 # ClinFusion also takes GPUs 2 and 1 (after CT-CHAT) without MedARC
  local ng=(0 2 3); has ctchat || ng=(0 1 2 3); has clin && ng=(0)  # NV-Reason-CT: 2 shards per GPU it can have
  if has nv && [ "$(ndone "$CT/nvreason_ct_fix")" -lt 1564 ]; then
    for ((i = 0; i < 2 * ${#ng[@]}; i++)); do
      launch "${ng[$((i % ${#ng[@]}))]}" 22 "$SL/nv_s$i.log" nv "$i" $((2 * ${#ng[@]})); done; fi
  if has ctchat && [ "$(ndone "$CT/ct_chat_fix")" -lt 1564 ]; then launch 1 32 "$SL/ctchat.log" ctchat; fi
  if has medarc && [ "$(ndone "$INHOUSE/medarc_fix")" -lt 2953 ]; then
    for i in 0 1 2 3; do launch 2 22 "$SL/medarc_s$i.log" medarc "$i" 4; done; fi
  if has clin && [ "$(ndone "$CT/clinfusion_8b_fix")" -lt 1564 ]; then
    for ((i = 0; i < 3 * ${#cg[@]}; i++)); do
      launch "${cg[$((i % ${#cg[@]}))]}" 30 "$SL/clin_s$i.log" clin "$i" $((3 * ${#cg[@]})); done; fi
  if jct_on || jinhouse_on; then
    if [ "$DRY" != 1 ] && { has nv || has ctchat || has clin || has medarc; }; then sleep 720; fi   # pinned models first
    if jct_on && [ "$(ndone "$CT/$J")" -lt 1564 ]; then
      for i in $(seq 0 7); do launch any 10 "$SL/jct_s$i.log" jct "$i" 8; done; fi
    if jinhouse_on && [ "$(ndone "$INHOUSE/$J")" -lt 2953 ]; then
      for i in $(seq 0 9); do launch any 10 "$SL/jinhouse_s$i.log" j_inhouse "$i" 10; done; fi
  fi
  for p in "${pids[@]}"; do wait "$p"; done
}
merge_nv(){
  (cd "$LX" && MPLCONFIGDIR="$SL/mpl" .venv/bin/python -m scripts.nvreasonct_report_merge --output_dir "$CT/nvreason_ct_fix/raw")
  python3 - "$CT/nvreason_ct_fix/raw/nvreasonct_reports.jsonl" "$VOLS" "$CT/nvreason_ct_fix/reports.csv" <<'EOF'
import csv, json, re, sys
def report(r):                                   # Findings + Impression, as the paper scores; no thinking, no <answer> block
    r = r.split("</think>")[-1]
    r = re.sub(r"<answer>.*?</answer>", " ", r, flags=re.S | re.I); r = re.sub(r"</?answer[^>]*>", " ", r, flags=re.I)
    m = re.search(r"FINDINGS?\s*:", r, flags=re.I)
    return re.sub(r"\s+", " ", r[m.start():] if m else r).strip()
rows = {}
for l in open(sys.argv[1]):
    x = json.loads(l); v = x["id"] if x["id"].endswith(".nii.gz") else x["id"] + ".nii.gz"; rows[v] = report(x["report"])
order = [v.strip() for v in open(sys.argv[2]) if v.strip()]
w = csv.writer(open(sys.argv[3], "w", newline="", encoding="utf-8")); w.writerow(["VolumeName", "generated_report"])
w.writerows([v, rows[v]] for v in order if v in rows)
print(f"NV-Reason-CT: {sum(v in rows for v in order)}/{len(order)} reports -> {sys.argv[3]}")
EOF
}
merge_all(){
  if has nv; then merge_nv; fi
  if has clin; then python3 "$EB/common/ctrate.py" --merge "$CT/clinfusion_8b_fix"; fi
  if has medarc; then (cd "$EB" && python3 -m common.cohort --merge inhouse "$INHOUSE/medarc_fix"); fi
  if jct_on; then python3 "$EB/common/ctrate.py" --merge "$CT/$J"; fi
  if jinhouse_on; then (cd "$EB" && python3 -m common.cohort --merge inhouse "$INHOUSE/$J"); fi
  return 0
}
score(){
  export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
  local PYV="$R/.venv/bin/python" specs=() ct=() inhouse=() mspecs=() a
  if jct_on; then ct+=("$J"); fi
  if jinhouse_on; then inhouse+=("$J"); mspecs+=("$J=Ker-VLJEPA-3B"); fi
  if has nv; then ct+=(nvreason_ct_fix); fi
  if has ctchat; then ct+=(ct_chat_fix); fi
  if has clin; then ct+=(clinfusion_8b_fix); fi
  if has medarc; then inhouse+=(medarc_fix); mspecs+=("medarc_fix=MedARC (4B)"); fi
  for a in "${ct[@]}"; do [ -s "$CT/$a/reports.csv" ] && specs+=("$a=$CT/$a/reports.csv"); done
  say "scoring CT-RATE: ${specs[*]}"
  "$PYV" -u "$SC/score_csv_arms.py" "$SC/ci_fix1012$T" "${specs[@]}" >"$SL/score_csv$T.log" 2>&1 & local p1=$!
  "$PYV" -u "$SC/loc/score_loc.py" --datasets ctrate --only-extra --extra "${specs[@]/#/ctrate:}" --workers 8 \
    --out "$SC/loc_fix1012$T" >"$SL/score_loc$T.log" 2>&1 & local p2=$!
  if [ "${#inhouse[@]}" -gt 0 ]; then
    for a in "${inhouse[@]}"; do                               # in-house arm CSVs for RATE (never overwrite)
      [ -e "$RATE_DIR/arms/$a.csv" ] || cp "$INHOUSE/$a/rate_arm.csv" "$RATE_DIR/arms/$a.csv"
    done
    say "in-house German RATE-87: ${inhouse[*]}"
    ( exec 8>"$R/runs/external_baselines/judge.lock"; flock 8
      ARMS="${inhouse[*]}" GPUS=0,1,2,3 DP=4 bash "$RATE_DIR/run_german_f1.sh" ) >"$SL/rate$T.log" 2>&1   # DP: one judge per GPU
    say "RATE exit $?"
  fi
  if [ "${#specs[@]}" -gt 0 ]; then                       # no CT-RATE arm in this run -> no CTFB judges
  say "CT-RATE CTFB"
  GPUS=0,1,2,3 PORT0=8400 SERVED=qwen LOGDIR="$SL/judges_ctfb$T" bash "$D/judged.sh" \
    bash -c '"$0" -u "$1/ctfb_judge/score_ctfb.py" "$2" "$JUDGE_URLS" "${@:3}"' "$PYV" "$EB" \
    "$R/runs/external_baselines/ci/ctfb_fix1012$T" "${specs[@]}" >"$SL/score_ctfb$T.log" 2>&1
  say "CTFB exit $?"
  fi
  [ "${#mspecs[@]}" -gt 0 ] && R="$R" GPUS=0,1,2,3 PORT0=8400 SERVED= LOGDIR="$SL/judges_inhouse$T" bash "$D/judged.sh" \
    bash -c 'CTFB_JUDGES="$JUDGE_URLS" INHOUSE_RECORDS_DIR="$R/runs/symbolic_ofix/inhouse/records_test_v2" \
      "$0" -u "$1" "$2" meas,rate87,ctfb,crg "${@:3}"' "$PYV" "$SC/score_inhouse_arms.py" \
    "$SC/inhouse_fix1012$T" "${mspecs[@]}" >"$SL/score_inhouse$T.log" 2>&1 && say "in-house scoring done"
  wait "$p1"; say "CT-RATE CPU metrics exit $?"; wait "$p2"; say "CT-RATE localization exit $?"
  "$PYV" - "$R" "$T" <<'EOF'
import json, sys
from pathlib import Path
R, T = Path(sys.argv[1]), sys.argv[2]
def pts(d, pre=""):
    if isinstance(d, dict):
        if "point" in d:
            yield pre, d["point"]; return
        for k, v in d.items():
            yield from pts(v, f"{pre}.{k}" if pre else k)
for d in (f"ci/scores/ci_fix1012{T}", f"ci/ctfb_fix1012{T}", f"ci/scores/loc_fix1012{T}", f"ci/scores/inhouse_fix1012{T}"):
    for f in sorted((R / "runs/external_baselines" / d / "bootstrap").glob("*.json")):
        j = json.load(open(f))
        for arm, v in (j.get("ctrate", j) if isinstance(j, dict) else {}).items():
            if isinstance(v, dict):
                print(f"{d.split('/')[-1]:12s} {f.stem:24s} {arm:24s}",
                      " ".join(f"{k}={x:.4g}" for k, x in list(pts(v))[:10] if isinstance(x, (int, float))))
EOF
}
case "${1:-}" in
  start)
    alive && { echo "already running (pgid $(cat "$PIDF")); log $LOG"; exit 0; }
    setsid nohup bash "$0" _driver >>"$LOG" 2>&1 </dev/null &
    sleep 2; echo "started; log $LOG"; tail -n 2 "$LOG" ;;
  _driver)
    [ "$DRY" = 1 ] || echo $$ >"$PIDF"
    [ -s "$CT/ct_chat_fix/val_reports_1564.csv" ] || python3 - "$VOLS" /workspace/data/ct_rate/reports/validation_reports.csv \
        "$CT/ct_chat_fix/val_reports_1564.csv" <<'EOF'
import csv, sys
csv.field_size_limit(10 ** 9)
keep = {v.strip() for v in open(sys.argv[1]) if v.strip()}
r = csv.DictReader(open(sys.argv[2], encoding="utf-8")); rows = [x for x in r if x["VolumeName"] in keep]
w = csv.DictWriter(open(sys.argv[3], "w", newline="", encoding="utf-8"), fieldnames=r.fieldnames); w.writeheader(); w.writerows(rows)
print(f"CT-CHAT volume list: {len(rows)} rows")
EOF
    for round in 1 2; do                                  # round 2 only re-launches arms that are still incomplete
      say "generation round $round"; gen_round
      [ "$DRY" = 1 ] && exit 0
      merge_all
    done
    say "generated: NV $(ndone "$CT/nvreason_ct_fix") CT-CHAT $(ndone "$CT/ct_chat_fix") ClinFusion $(ndone "$CT/clinfusion_8b_fix")" \
        "JEPA-CT $(ndone "$CT/$J") (of 1564) | MedARC $(ndone "$INHOUSE/medarc_fix") JEPA-in-house $(ndone "$INHOUSE/$J") (of 2953)"
    score
    say "all done"; rm -f "$PIDF" ;;
  status)
    alive && echo "running (pgid $(cat "$PIDF"))" || echo "not running"
    tail -n 3 "$LOG" 2>/dev/null
    echo "NV-Reason-CT $(ndone "$CT/nvreason_ct_fix")/1564 | CT-CHAT $(ndone "$CT/ct_chat_fix")/1564 | ClinFusion" \
         "$(ndone "$CT/clinfusion_8b_fix")/1564 | JEPA CT-RATE $(ndone "$CT/$J")/1564"
    echo "MedARC in-house $(ndone "$INHOUSE/medarc_fix")/2953 | JEPA in-house $(ndone "$INHOUSE/$J")/2953"
    for f in "$SL"/score_*.log "$SL"/rate$T.log; do [ -f "$f" ] && echo "$(basename "$f"): $(tail -n 1 "$f" | cut -c1-140)"; done ;;
  stop)
    alive && { kill -TERM -- "-$(cat "$PIDF")"; echo "stopped pgid $(cat "$PIDF")"; rm -f "$PIDF"; } || echo "not running" ;;
  *) sed -n 2,15p "$0"; exit 2 ;;
esac
