#!/usr/bin/env bash
# STAGE 0 (CPU): assemble the filtered mask tree = Arm-2's exact training set
# (VISTA organs + TS pleural/pericardial effusion + LUNA16 nodules; no DLCS/VoxTell).
# Self-detaches, logs to text_route/vista_worksheets/logs/00_masks.log.
#   SMOKE=1 bash 00_masks.sh   # 1 scan + record GATE (do this FIRST)
#   bash 00_masks.sh           # full val + train
set -uo pipefail
REPO=/workspace/code
RG=/workspace/code
PY="${PYTHON:-python}"
MASKS=/workspace/data/ct_rate/masks_symbolic_vista
LOG="$REPO/text_route/vista_worksheets/logs"; mkdir -p "$LOG"
SMOKE="${SMOKE:-0}"
if [[ -z "${_CHILD:-}" ]]; then
  _CHILD=1 setsid nohup bash "$0" "$@" > "$LOG/00_masks.log" 2>&1 &
  echo "[00_masks] detached (SMOKE=$SMOKE) -> tail -f $LOG/00_masks.log"; exit 0
fi
say(){ echo -e "\n=== [00_masks $(date '+%F %T')] $* ==="; }
if [[ "$SMOKE" == 1 ]]; then
  say "SMOKE: build 1 val scan mask dir"
  python3 "$REPO/text_route/vista_worksheets/00_build_masks.py" --split val --out-root "$MASKS" --limit 1 || exit 1
  say "GATE: build 1 record, confirm nodule(LUNA)/aorta/effusion rows are present"
  "$PY" "$RG/text_route/report_writer/record.py" --manifest "$MASKS/manifest_val.csv" --out /tmp/rec_smoke --limit 1 --workers 1 || exit 1
  "$PY" -c "import json,glob;p=glob.glob('/tmp/rec_smoke/*.json')[0];d=json.load(open(p));import pprint;print(p);pprint.pprint(d)"
  say "GATE DONE — eyeball the record above. If nodules are empty, fix the luna->lung_nodules rename in 00_build_masks.py, then re-smoke."
  exit 0
fi
say "val masks";   python3 "$REPO/text_route/vista_worksheets/00_build_masks.py" --split val   --out-root "$MASKS" || exit 1
say "train masks"; python3 "$REPO/text_route/vista_worksheets/00_build_masks.py" --split train --out-root "$MASKS" || exit 1
say "DONE -> manifests: $MASKS/manifest_{val,train}.csv"
