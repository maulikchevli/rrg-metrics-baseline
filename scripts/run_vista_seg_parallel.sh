#!/usr/bin/env bash
# =============================================================================
# VISTA-3D anatomy segmentation over the FULL CT-RATE train manifest, run as many
# INDEPENDENT single-GPU workers — NO distributed computing (no torchrun/DDP/NCCL).
#
# WHY OVERSUBSCRIBE (PER_GPU>1): the pipeline is CPU/IO-bound, not GPU-bound. Each
# volume is ~35-70 s of load + 1.5mm resample + invert-back + gzip-save but only a
# few seconds of GPU forward, so ONE process/GPU leaves the GPU idle ~90% of the
# time (measured ~3.5 vol/min on 3 GPUs => ~100 h). Running several processes per
# GPU overlaps one worker's CPU/IO with another's GPU forward and fills the card.
# Matches the team's rule: CT-load-bound jobs need WORKERS >> #GPUs (384-thread box).
#
#   PER_GPU=4 bash scripts/run_vista_seg_parallel.sh "0,1,2"    # 12 workers (4/GPU)
#   PER_GPU=6 bash scripts/run_vista_seg_parallel.sh "0,1,2"    # push harder
#   DRY=1 PER_GPU=2 bash scripts/run_vista_seg_parallel.sh "0"  # shard+print, no GPU
#
# Tune PER_GPU up while watching `nvidia-smi` (util -> ~90%+) and GPU memory (each
# worker ~2-3 GB) and disk bandwidth. Crash-isolated + resume-safe (skip-existing).
# Masks land in each study's mask_dir (/workspace/data/ct_rate/masks/...); the VISTA
# multilabel scratch stays on /workspace/data/cache. Run SMOKE first via run_vista_seg.sh.
# =============================================================================
set -uo pipefail
GPUS="${1:-0,1,2}"
PER_GPU="${PER_GPU:-4}"
NOSKIP="${NOSKIP:-0}"   # 1 -> regenerate ALL studies (overwrite existing TS masks)
# MULTILABEL MODE: one .nii.gz per study to this SHARED persistent dir (no 25-file split;
# resume = multilabel exists, works across restarts). Empty = legacy per-organ-mask mode.
VISTA_ML_DIR="${VISTA_ML_DIR:-/workspace/data/ct_rate/vista_multilabels/ct_rate_train}"

REPO="/workspace/code"
MB="${REPO}/shared/segmentation_toolbox"
RUN="${REPO}/scripts/run_vista_seg.sh"
MANIFEST="${MANIFEST:-${REPO}/text_route/report_writer/data/cohorts/full_train_seg_manifest.csv}"
VISTA_VENV="${VISTA_VENV:-/workspace/.venvs/vista}"
STAGE_BASE="${VISTA_STAGE_BASE:-/workspace/data/cache/vista_stage}"   # scratch/cache -> /workspace/data/cache
LOGDIR="${LOGDIR:-${MB}/logs}"
VPY="${VISTA_VENV}/bin/python"

[[ -x "$VPY" ]]      || { echo "REFUSING: VISTA venv missing: $VPY — run scripts/setup_vista_venv.sh"; exit 1; }
[[ -f "$MANIFEST" ]] || { echo "REFUSING: manifest missing: $MANIFEST"; exit 1; }
[[ -f "$RUN" ]]      || { echo "REFUSING: launcher missing: $RUN"; exit 1; }
[[ "$PER_GPU" -ge 1 ]] || { echo "REFUSING: PER_GPU must be >=1"; exit 1; }
mkdir -p "$LOGDIR" "$STAGE_BASE" 2>/dev/null || true

IFS=',' read -ra GARR <<< "$GPUS"
K=${#GARR[@]}
[[ "$K" -ge 1 ]] || { echo "REFUSING: no GPUs in '$GPUS'"; exit 1; }
W=$(( K * PER_GPU ))   # total workers

# Namespace the whole run by PER_GPU: changing PER_GPU changes #shards, so isolating
# by p<PER_GPU> stops a new run from inheriting stale per-worker symlinks (the bundle
# scans the WHOLE input dir). Same PER_GPU re-run lands in the same tree -> resumes.
RUNROOT="${STAGE_BASE}/p${PER_GPU}"

# --- round-robin shard of the REMAINING (not-yet-done) volumes into W shards ---
# Sharding only the remainder means a RELAUNCH truly REBALANCES the leftover work across
# all W workers (a straggler tail from static shards is redistributed evenly), instead of
# re-creating the same imbalanced shards. "Done" = its multilabel exists in VISTA_ML_DIR.
SHARDROOT="${RUNROOT}/shards"
rm -rf "$SHARDROOT"; mkdir -p "$SHARDROOT"
"$VPY" - "$MANIFEST" "$SHARDROOT" "$W" "${VISTA_ML_DIR:-}" <<'PY'
import csv, os, sys
man, root, w, mldir = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
rows = list(csv.reader(open(man)))
hdr, body = rows[0], rows[1:]
vi = hdr.index("VolumeName")
def done(r):
    if not mldir: return False
    vn = r[vi]; stem = vn[:-7] if vn.endswith(".nii.gz") else vn
    return os.path.isfile(os.path.join(mldir, stem, f"{stem}_trans.nii.gz"))
todo = [r for r in body if not done(r)]   # only what's left -> even rebalance on relaunch
for i in range(w):
    with open(os.path.join(root, f"shard_{i}.csv"), "w", newline="") as f:
        cw = csv.writer(f); cw.writerow(hdr); cw.writerows(todo[i::w])
print(f"[parallel] {len(body)} total, {len(todo)} remaining -> {w} balanced shards")
PY

# --- launch W single-GPU workers; worker i -> GPU GARR[i % K] (PER_GPU per GPU) -----
echo "[parallel] GPUs=$GPUS  PER_GPU=$PER_GPU  -> $W workers"
pids=(); tags=()
for (( i=0; i<W; i++ )); do
  g="${GARR[$(( i % K ))]}"
  log="${LOGDIR}/vista_par_w$(printf '%02d' "$i")_gpu${g}.log"
  # pass the physical GPU id as $1 -> driver sets CUDA_VISIBLE_DEVICES=$g and (1 GPU)
  # takes the NON-distributed single-GPU path. Own MANIFEST shard + own VISTA_STAGE.
  MANIFEST="${SHARDROOT}/shard_${i}.csv" \
  VISTA_STAGE="${RUNROOT}/w$(printf '%02d' "$i")" \
  VISTA_ML_DIR="$VISTA_ML_DIR" \
  NOSKIP="$NOSKIP" \
    bash "$RUN" "$g" >"$log" 2>&1 &
  pids+=($!); tags+=("w${i}/gpu${g}")
  echo "[parallel] $(printf 'w%02d' "$i") -> GPU $g  pid $!  -> $log"
done

echo "[parallel] ${#pids[@]} workers running; waiting..."
fail=0
for j in "${!pids[@]}"; do
  wait "${pids[$j]}" || { echo "[parallel] ${tags[$j]} exited NON-ZERO"; fail=$((fail+1)); }
done
echo "[parallel] done — ${fail}/${W} worker(s) failed. Logs: ${LOGDIR}/vista_par_w*.log"
exit "$fail"
