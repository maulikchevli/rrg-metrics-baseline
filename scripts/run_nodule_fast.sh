#!/usr/bin/env bash
# =============================================================================
# DLCS-De nodule DETECTION + SEGMENTATION pass (run_nodule_fast.py) over the CT-RATE train set.
# Scripted MONAI RetinaNet (DLCSD-mD.pt) detects -> HU-threshold-in-box segmentation -> labeled
# voxel mask. ISA-L load + threaded prefetch + GPU-resident resample. Per study writes:
#   dlcs_nodules.nii.gz  (uint8 labeled mask, native grid — feeds geometry_driver.measure_nodules)
#   nodule_detections.json (lossless boxes+scores+long-axis + seg_label). NON-DESTRUCTIVE: does
#   NOT touch the TS lung_nodules.nii.gz (kept for the DLCS-vs-TS val benchmark). Resumable, atomic.
#
#   GPUS=0,1,2,3 PER_GPU=2 bash scripts/run_nodule_fast.sh     # launch (detached tmux)
#   tmux attach -t nodule_fast                                 # watch
#   tmux ls | grep nodule_fast                                 # is it alive?
#
# H100 SATURATION: the pipeline is CPU/IO-bound (89MB CT decompress + resample); the GPU
# forward is a burst. Fill the cards by OVERSUBSCRIBING (PER_GPU>1) so one worker's load
# overlaps another's inference — matches the VISTA/effusion rule "CT-load-bound -> WORKERS
# >> #GPUs". Start PER_GPU=2, raise while `nvidia-smi` util climbs toward ~100% AND VRAM /
# CPU / disk have headroom; back off if it OOMs (RetinaNet 512x512x208 windows are heavy).
# Each worker self-gates on its FIRST volume (aborts loudly if the detector wiring breaks).
# Requires monai(detection)+isal in .venv_unified. Caches -> /workspace/data/cache. Resume = re-run.
# =============================================================================
set -uo pipefail
REPO="/workspace/code"
MB="${REPO}/shared/segmentation_toolbox"
VPY="${PYTHON:-python}"
MANIFEST="${MANIFEST:-${REPO}/text_route/report_writer/data/cohorts/full_train_seg_manifest.csv}"
WEIGHTS="${WEIGHTS:-/workspace/data/cache/measure_cache/nodule_models/DLCSD-mD.pt}"
GPUS="${GPUS:-0,1,2,3}"
PER_GPU="${PER_GPU:-2}"
SW_BATCH="${SW_BATCH:-1}"          # raise to fill VRAM once util is confirmed
OVERLAP="${OVERLAP:-0.25}"
SEG_SCORE="${SEG_SCORE:-0.1}"      # paint a mask only for boxes >= this (floor ~0.055 = junk); PROVISIONAL until val benchmark
# model knobs (defaults = DLCS; MONAI LUNA16 = NORM=scale01 CLIP=-1024,300 ROI=512,512,192 DETS=300)
NORM="${NORM:-zscore_clip}"; CLIP="${CLIP:--1000,500}"; ROI="${ROI:-512,512,208}"
DETS="${DETS:-150}"; MASK_NAME="${MASK_NAME:-dlcs_nodules.nii.gz}"; JSON_NAME="${JSON_NAME:-nodule_detections.json}"
CACHE="${CACHE:-/workspace/data/cache/measure_cache}"
LOGDIR="${MB}/logs"
SESSION="nodule_fast"

[[ -x "$VPY" ]]         || { echo "REFUSING: venv missing $VPY"; exit 1; }
[[ -f "$MANIFEST" ]]    || { echo "REFUSING: manifest missing $MANIFEST"; exit 1; }
[[ -f "$WEIGHTS" ]]     || { echo "REFUSING: DLCS-De weights missing $WEIGHTS"; exit 1; }
"$VPY" -c "import isal, scipy.ndimage, monai.apps.detection" 2>/dev/null \
  || { echo "REFUSING: need isal + scipy + monai(detection) in .venv_unified"; exit 1; }

if [[ -z "${TMUX:-}" && "${1:-}" != "--in-tmux" ]]; then
  command -v tmux >/dev/null || { echo "install tmux, or: nohup bash $0 --in-tmux &"; exit 1; }
  mkdir -p "$LOGDIR"
  tmux has-session -t "$SESSION" 2>/dev/null && { echo "killing old $SESSION"; tmux kill-session -t "$SESSION"; }
  pkill -f 'run_nodule_fast\.py' 2>/dev/null && { echo "killed stale"; sleep 3; } || true
  tmux new-session -d -s "$SESSION" \
    "GPUS='${GPUS}' PER_GPU='${PER_GPU}' MANIFEST='${MANIFEST}' WEIGHTS='${WEIGHTS}' \
     SW_BATCH='${SW_BATCH}' OVERLAP='${OVERLAP}' SEG_SCORE='${SEG_SCORE}' \
     NORM='${NORM}' CLIP='${CLIP}' ROI='${ROI}' DETS='${DETS}' MASK_NAME='${MASK_NAME}' JSON_NAME='${JSON_NAME}' \
     bash '$0' --in-tmux; \
     echo; echo '=== nodule_fast finished/paused (Ctrl-b d to detach) ==='; read _"
  echo "Launched tmux '${SESSION}' on GPUs ${GPUS} (${PER_GPU}/GPU, sw_batch=${SW_BATCH})."
  echo "  watch:  tmux attach -t ${SESSION}     logs: ${LOGDIR}/nodfast_*.log"
  echo "  count:  find /workspace/data/ct_rate/masks/ct_rate_train -name nodule_detections.json | wc -l"
  exit 0
fi

export TOTALSEG_HOME_DIR="${TOTALSEG_HOME_DIR:-${MB}/.totalseg}"
export TMPDIR="${TMPDIR:-${CACHE}/.tmp_nodfast}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${CACHE}/.mpl}"
export HF_HOME="${HF_HOME:-${CACHE}/.hf_cache}"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$LOGDIR" 2>/dev/null || true
cd "$MB"

IFS=',' read -ra G <<< "$GPUS"; K=${#G[@]}; W=$(( K * PER_GPU ))
echo "[nodule_fast] $(date +%F' '%T)  ${W} workers over ${K} GPU(s) (${PER_GPU}/GPU)"
pids=()
for (( i=0; i<W; i++ )); do
  g="${G[$(( i % K ))]}"
  log="${LOGDIR}/nodfast_w$(printf '%02d' "$i")_gpu${g}.log"
  "$VPY" run_nodule_fast.py --manifest "$MANIFEST" --weights "$WEIGHTS" --gpu "$g" \
    --shard "${i}/${W}" --skip-existing --sw-batch "$SW_BATCH" --overlap "$OVERLAP" \
    --seg-score "$SEG_SCORE" --norm "$NORM" --clip="$CLIP" --roi "$ROI" --dets-per-img "$DETS" \
    --mask-name "$MASK_NAME" --json-name "$JSON_NAME" > "$log" 2>&1 &
  pids+=($!); echo "  w$(printf '%02d' "$i") -> GPU ${g}  ($(basename "$log"))"
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail+1)); done
echo "[nodule_fast] all workers exited (${fail} non-zero). Re-run to resume."
