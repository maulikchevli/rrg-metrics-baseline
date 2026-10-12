#!/usr/bin/env bash
# =============================================================================
# Fire-and-forget segmentation chain for the in-house chest-CT cohort.
# Runs stages ONE AFTER ANOTHER; each GPU stage saturates all 4 GPUs. Every stage
# is resume/skip-safe, so relaunching the chain rebalances only leftover work.
#
#   A'  spacing-uniformity exclusion  (CPU, probe_bench venv)   [non-fatal]
#   A0  DICOM->NPZ (only if INHOUSE_BUILD_NPZ=1, e.g. COHORT=train)  (CPU) [slow DICOM pass]
#   A   {accnr}.nii.gz  (NPZ->NIfTI, DICOM fallback)        (CPU, probe_bench venv)
#   B   build inhouse_seg_manifest.csv                          (CPU)
#   C   VISTA3D organs+lobes  (CT_BODY)   4 GPUs x VISTA_PER_GPU workers   [blocks]
#   D   TS pleural+pericardial effusion   4 GPUs x TS_PER_GPU workers      [blocks]
#   E   MONAI LUNA16 lung_nodules.nii.gz  4 GPUs x TS_PER_GPU workers      [blocks]
#
# LAUNCH (single detached command):
#   mkdir -p /workspace/data/cache/measure_cache/.tmp
#   COHORT=train nohup bash inhouse_seg/run_inhouse_seg_chain.sh \
#        >/workspace/data/cache/measure_cache/.tmp/inhouse_chain_train.out 2>&1 &
#
# Optional overrides:  COHORT=test|train ; START_AT=A0|A|C ; LIMIT=5 (smoke) ; GPUS_ALL=0,1,2,3
# =============================================================================
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/inhouse_seg_env.sh"

START_AT="${START_AT:-Aprime}"     # Aprime|A0|A|B|C|D|E
LIMIT="${LIMIT:-0}"                # >0 = convert only N vols (end-to-end smoke)

CHAINLOG="$INHOUSE_LOGDIR/chain_${COHORT}_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$INHOUSE_LOGDIR" "$CACHE_BASE/.tmp" 2>/dev/null || true
exec > >(tee -a "$CHAINLOG") 2>&1
say(){ echo "[chain $(date +%F' '%T)] $*"; }
order(){ case "$1" in Aprime)echo 0;;A0)echo 1;;A)echo 2;;B)echo 3;;C)echo 4;;D)echo 5;;E)echo 6;;esac; }
ge(){ [ "$(order "$1")" -ge "$(order "$START_AT")" ]; }

say "START chain COHORT=$COHORT (START_AT=$START_AT, GPUS=$GPUS_ALL, source=$INHOUSE_SOURCE). CT cohort. log=$CHAINLOG"

# --- preflight: fail FAST (not after the slow DICOM pass) if outputs aren't writable ---
PRECHK=("$INHOUSE_NIFTI_DIR" "$INHOUSE_MASK_ROOT" "$(dirname "$MANIFEST")")
[ "${INHOUSE_BUILD_NPZ:-0}" = "1" ] && PRECHK+=("$INHOUSE_NPZ_DIR")
for d in "${PRECHK[@]}"; do
  mkdir -p "$d" 2>/dev/null || { say "ABORT: cannot create $d — edit inhouse_seg_env.sh to a writable path"; exit 1; }
  t="$d/.wtest.$$"; ( : > "$t" ) 2>/dev/null && rm -f "$t" \
    || { say "ABORT: $d not writable — edit inhouse_seg_env.sh to a writable path"; exit 1; }
done
say "preflight OK — outputs writable"

# --- Stage A' : broken-geometry exclusion list (CPU; non-fatal) --------------
if ge Aprime; then
  say "A': spacing-uniformity exclusion -> $INHOUSE_EXCLUDE"
  mkdir -p "$(dirname "$INHOUSE_EXCLUDE")" 2>/dev/null || true
  ( cd "$PROBE_BENCH" && "$LEX_PY" -m scripts.inhouse_check_spacing_uniformity \
      --parquet "$INHOUSE_PARQUET" \
      --out-excl "$INHOUSE_EXCLUDE" \
      --out-tsv "$(dirname "$INHOUSE_EXCLUDE")/spacing_uniformity.tsv" \
      --threshold 0.5 --workers 16 ) \
    || say "A' WARN: exclusion step failed (pydicom?); continuing with NO exclusions"
  [ -f "$INHOUSE_EXCLUDE" ] && say "A': excluded $(wc -l < "$INHOUSE_EXCLUDE") series" || : > /dev/null
fi

# --- Stage A0 : DICOM->NPZ (train has no cache; proven probe_bench converter) -----
# Writes {accnr}.npz into the SHARED preprocessed/ dir (skip-existing, accnr-keyed).
# This is the one slow pass over raw DICOM; the NPZ is reusable for encoder/report-gen.
if ge A0 && [ "${INHOUSE_BUILD_NPZ:-0}" = "1" ]; then
  say "A0: DICOM->NPZ -> $INHOUSE_NPZ_DIR (train has no cache; slow DICOM pass)"
  ( cd "$PROBE_BENCH" && "$LEX_PY" -m scripts.inhouse_convert_dicom_to_npz \
      --parquet "$INHOUSE_PARQUET" --out-dir "$INHOUSE_NPZ_DIR" --workers 16 --limit "$LIMIT" ) \
    || { say "A0 FAILED (DICOM->NPZ)"; exit 1; }
fi

# --- Stage A : NPZ->NIfTI (DICOM fallback), skip-existing --------------------
if ge A; then
  say "A: ${INHOUSE_SOURCE}->NIfTI -> $INHOUSE_NIFTI_DIR (limit=$LIMIT)"
  EXCL_ARG=(); [ -f "$INHOUSE_EXCLUDE" ] && EXCL_ARG=(--exclude-file "$INHOUSE_EXCLUDE")
  "$LEX_PY" "$HERE/npz_or_dicom_to_nifti.py" \
      --parquet "$INHOUSE_PARQUET" --npz-dir "$INHOUSE_NPZ_DIR" --out-dir "$INHOUSE_NIFTI_DIR" \
      --source "$INHOUSE_SOURCE" --workers 16 --limit "$LIMIT" "${EXCL_ARG[@]}" \
    || { say "A FAILED (conversion)"; exit 1; }
fi

# --- Stage B : seg manifest --------------------------------------------------
if ge B; then
  say "B: build manifest -> $MANIFEST"
  "$LEX_PY" "$HERE/build_inhouse_seg_manifest.py" \
      --parquet "$INHOUSE_PARQUET" --nifti-dir "$INHOUSE_NIFTI_DIR" \
      --mask-root "$INHOUSE_MASK_ROOT" --out "$MANIFEST" \
    || { say "B FAILED (manifest)"; exit 1; }
  NVOL=$(( $(wc -l < "$MANIFEST") - 1 )); say "B: manifest has $NVOL volumes"
fi

# --- Stage C : VISTA3D organs + lobes (blocks until all workers exit) --------
if ge C; then
  say "C: VISTA organs+lobes  (4 GPUs, PER_GPU=$VISTA_PER_GPU, CT_BODY, no --modality)"
  PER_GPU="$VISTA_PER_GPU" \
  MANIFEST="$MANIFEST" \
  VISTA_ML_DIR="$VISTA_ML_DIR" \
  VISTA_STAGE_BASE="$VISTA_STAGE_BASE" \
  VISTA_NO_EMPTY_CACHE=1 \
    bash "$REPO/scripts/run_vista_seg_parallel.sh" "$GPUS_ALL"
  say "C: VISTA done (multilabels -> $VISTA_ML_DIR/<accnr>/<accnr>_trans.nii.gz)"
  # OPTIONAL per-organ split (CPU) — uncomment if you need per-organ masks in mask_dir.
  # Verify it globs the multilabels first (reads the p<PER_GPU> stage tree):
  #   MANIFEST="$MANIFEST" WORKERS=48 bash "$REPO/scripts/run_vista_split.sh" \
  #       "$VISTA_STAGE_BASE/p$VISTA_PER_GPU"
fi

# --- Stage D : effusion (--in-tmux => foreground, blocks) --------------------
if ge D; then
  say "D: TS pleural+pericardial effusion  (4 GPUs, PER_GPU=$TS_PER_GPU)"
  GPUS="$GPUS_ALL" PER_GPU="$TS_PER_GPU" MANIFEST="$MANIFEST" \
    bash "$REPO/scripts/run_effusion_fast.sh" --in-tmux
  say "D: effusion done"
fi

# --- Stage E : nodules (--in-tmux => foreground, blocks) ---------------------
if ge E; then
  say "E: MONAI LUNA16 lung nodules -> lung_nodules.nii.gz  (4 GPUs, PER_GPU=$TS_PER_GPU)"
  GPUS="$GPUS_ALL" PER_GPU="$TS_PER_GPU" MANIFEST="$MANIFEST" \
  WEIGHTS="$NODULE_WEIGHTS" NORM="$NODULE_NORM" CLIP="$NODULE_CLIP" ROI="$NODULE_ROI" DETS="$NODULE_DETS" \
  MASK_NAME="$NODULE_MASK_NAME" JSON_NAME="$NODULE_JSON_NAME" \
    bash "$REPO/scripts/run_nodule_fast.sh" --in-tmux
  say "E: nodules done"
fi

say "CHAIN COMPLETE. per-accnr masks under $INHOUSE_MASK_ROOT ; VISTA multilabels under $VISTA_ML_DIR"
