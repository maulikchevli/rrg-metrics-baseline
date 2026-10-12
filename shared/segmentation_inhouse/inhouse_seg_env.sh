#!/usr/bin/env bash
# =============================================================================
# Shared constants for segmenting the "in-house" cohort.
#
#   *** THE COHORT IS CT, NOT in-house. ***
#   every one of the 3001 volumes is a chest CT
#   (probe_bench/docs/inhouse_dataset_lessons_for_report_generation.md:9,47). So the
#   existing CT-RATE seg models (VISTA3D CT_BODY, TS effusion, DLCS nodules)
#   are the CORRECT models — DO NOT switch to total_mr / --modality INHOUSE_BODY.
#
# Sourced by run_inhouse_seg_chain.sh. Override any var by exporting it first.
# =============================================================================
set -uo pipefail

# --- repos / interpreters (not dataset-specific — keep) ----------------------
export REPO=/workspace/code
export MB="$REPO/shared/segmentation_toolbox"
export PROBE_BENCH=/workspace/third_party/probe_bench
export LEX_PY="$PROBE_BENCH/.venv/bin/python"          # has SimpleITK+pydicom+pandas (DICOM/NPZ IO)

# --- cohort switch: COHORT=test (3001 vols, has NPZ cache) | train (3091, no cache) ---
#     test  = /workspace/data/inhouse/explore/cohort_test.parquet   (split=test)
#     train = .../cohort_train.parquet (split=train); NO NPZ cache -> Stage A0 builds it.
export COHORT="${COHORT:-test}"
export INHOUSE_NPZ_DIR=/workspace/data/inhouse/preprocessed        # shared, accnr-keyed
if [ "$COHORT" = "train" ]; then
  export INHOUSE_PARQUET=/workspace/data/inhouse/explore/cohort_train.parquet
  export INHOUSE_NIFTI_DIR=/workspace/data/inhouse_imaging_data_nifti_train
  export INHOUSE_MASK_ROOT=/workspace/data/inhouse/lung_masks_train
  export INHOUSE_EXCLUDE="$PROBE_BENCH/results/inhouse_dataset/excluded_accnrs_train.txt"
  export MANIFEST="$REPO/text_route/report_writer/data/cohorts/inhouse_seg_manifest_train.csv"
  export VISTA_ML_DIR=/workspace/data/cache/vista_multilabels/inhouse_train
  export VISTA_STAGE_BASE=/workspace/data/cache/vista_stage_train
  export INHOUSE_BUILD_NPZ="${INHOUSE_BUILD_NPZ:-1}"   # train has no NPZ -> DICOM->NPZ pass first (Stage A0)
else
  export INHOUSE_PARQUET=/workspace/data/inhouse/explore/cohort_test.parquet
  export INHOUSE_NIFTI_DIR=/workspace/data/inhouse/nifti_test
  export INHOUSE_MASK_ROOT=/workspace/data/inhouse/lung_masks
  export INHOUSE_EXCLUDE="$PROBE_BENCH/results/inhouse_dataset/excluded_accnrs.txt"
  export MANIFEST="$REPO/text_route/report_writer/data/cohorts/inhouse_seg_manifest.csv"
  export VISTA_ML_DIR=/workspace/data/cache/vista_multilabels/inhouse_test
  export VISTA_STAGE_BASE=/workspace/data/cache/vista_stage
  export INHOUSE_BUILD_NPZ="${INHOUSE_BUILD_NPZ:-0}"   # test NPZ cache already exists
fi
export INHOUSE_SOURCE="${INHOUSE_SOURCE:-npz}"   # npz (fast) — after A0 builds it, train reads npz too
export CACHE_BASE=/workspace/data/cache/measure_cache

# --- nodule detector: MONAI LUNA16 -> lung_nodules.nii.gz --------------------
# The symbolic_vista set KEEPS "LUNA16 nodules (lung_nodules.nii.gz)" and EXCLUDES
# DLCS (dlcs_nodules.nii.gz). So use the LUNA16 TorchScript model, NOT DLCSD-mD.pt.
export NODULE_WEIGHTS=/workspace/data/cache/measure_cache/nodule_models/luna16_monai.ts
export NODULE_NORM=scale01          # MONAI LUNA16 (ScaleIntensityRange->[0,1]); DLCS uses zscore_clip
export NODULE_CLIP=-1024,300        # LUNA16 HU window; DLCS uses -1000,500
export NODULE_ROI=512,512,192       # LUNA16 ROI; DLCS uses 512,512,208
export NODULE_DETS=300              # LUNA16 dets/img; DLCS uses 150
export NODULE_MASK_NAME=lung_nodules.nii.gz
export NODULE_JSON_NAME=luna_detections.json

# --- perf-critical VISTA knobs (do NOT change) -------------------------------
export VISTA_NO_EMPTY_CACHE=1     # ~2x faster (no per-patch empty_cache)
# VISTA_NUM_WORKERS must stay 0 (bundle puts tensors on cuda in the dataloader) — it defaults to 0.
# Reduce fragmentation OOM on the huge volumes (this cohort goes to 1184 slices; the
# Invertd/inverse-resample step allocates at native grid). Belt to VISTA_PER_GPU below.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# --- GPUs + per-GPU oversubscription -----------------------------------------
export GPUS_ALL="${GPUS_ALL:-0,1,2,3}"
export VISTA_PER_GPU="${VISTA_PER_GPU:-2}"   # 2/GPU: big volumes OOM'd at 4 (~28GB each on a 93GB card).
                                             # bump to 3-4 only if the cohort has no huge (>600-slice) volumes.
export TS_PER_GPU="${TS_PER_GPU:-2}"         # effusion + nodule

# --- logs --------------------------------------------------------------------
export INHOUSE_LOGDIR="$MB/logs/inhouse_seg"
mkdir -p "$INHOUSE_LOGDIR" 2>/dev/null || true
