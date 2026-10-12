#!/usr/bin/env bash
# =============================================================================
# FIRE-AND-FORGET: findings-classification on the WHOLE CT-RATE validation set.
# =============================================================================
# Launch once and walk away:
#     cd /workspace/code/text_route/probes
#     nohup bash run_findings_ctrate.sh > run_findings.$(date +%s).log 2>&1 &
#     disown
#
# What it does, end to end (each step is idempotent + resumable):
#   0. env (project venv + cache dirs; isolated uv venv for OrganLens).
#   1. set up OrganLens (clone + install + checkpoint download)          [GPU]
#   2. extract OrganLens embeddings on all 3039 CT-RATE val volumes       [GPU]
#      -> results/organlens_emb/organlens_ctrate.pt  (probe_bench cache fmt)
#   3. leakage-free leaderboard on CT-RATE (dedup 1564, patient-grouped)  [CPU]
#      -> COLIPRI vs Pillar-0 vs Merlin vs ... vs OrganLens (probe + knn)
#   4. final 18-label probe for the DECIDED encoder (COLIPRI)            [CPU]
#   5. regenerate results/RESULTS.md
#
# The clean encoders (COLIPRI/Pillar-0/Merlin/...) are already cached by probe_bench,
# so the only GPU work is the OrganLens extraction. CT-RATE is IN-DISTRIBUTION
# for OrganLens (adapted on CT-RATE train) -> its CT-RATE number here is a
# home-field number; the FAIR encoder decision also needs the held-out cohorts
# (see the RADCHEST/in-house block at the bottom -> extend once the probe_bench
# datasets.py path-mapping is provided).
#
# Env knobs:
#   ENCODER   (default colipri-crm)   the decided findings encoder for step 4
#   SKIP_ORGANLENS=1                  skip steps 1-2 (leaderboard on cached only)
#   ORGANLENS_CKPT=<path>             reuse an already-downloaded checkpoint
# =============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
VENV="${PYTHON:-python}"
ENCODER="${ENCODER:-colipri-crm}"
REF_CACHE="/workspace/data/inhouse_probe/embeddings/${ENCODER}_ctrate.pt"
TP="/workspace/third_party"
OL_DIR="${TP}/OrganLens"
OL_VENV="${HERE}/.venv_organlens"
OL_CKPT="${ORGANLENS_CKPT:-${HERE}/organlens_checkpoints/teacher_checkpoint.pth}"
OL_PT="${HERE}/results/organlens_emb/organlens_ctrate.pt"

export UV_CACHE_DIR="${TMPDIR:-/tmp}/uv-cache"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl"
export HF_HOME="${HERE}/.hf_cache"
mkdir -p "${UV_CACHE_DIR}" "${MPLCONFIGDIR}" "${HF_HOME}"

banner() { echo; echo "=========== $* ($(date +%H:%M:%S)) ==========="; }

banner "STEP 0  config"
echo "  encoder=${ENCODER}  ref=${REF_CACHE}"
[ -f "${REF_CACHE}" ] || { echo "MISSING ref cache ${REF_CACHE}"; exit 1; }

if [ "${SKIP_ORGANLENS:-0}" != "1" ]; then
  banner "STEP 1  set up OrganLens (clone + install + checkpoint)"
  mkdir -p "${TP}"
  if [ ! -d "${OL_DIR}/.git" ]; then
    git clone --depth 1 https://github.com/gezhixuan/OrganLens "${OL_DIR}"
  fi
  if [ ! -x "${OL_VENV}/bin/python" ]; then
    uv venv "${OL_VENV}" --python 3.10
  fi
  # OrganLens pins torch==2.8 (conflicts with the main venv's 2.6) -> isolated venv.
  "${OL_VENV}/bin/python" -c "import organlens" 2>/dev/null || \
    (cd "${OL_DIR}" && VIRTUAL_ENV="${OL_VENV}" uv pip install -e . && \
     VIRTUAL_ENV="${OL_VENV}" uv pip install huggingface_hub)
  if [ ! -f "${OL_CKPT}" ]; then
    "${OL_VENV}/bin/hf" download gezx1004/OrganLens \
      --local-dir "${HERE}/organlens_checkpoints" || \
      "${OL_VENV}/bin/python" -m huggingface_hub.commands.huggingface_cli download \
        gezx1004/OrganLens --local-dir "${HERE}/organlens_checkpoints"
  fi

  banner "STEP 2  extract OrganLens on full CT-RATE val (resumable, batch=${BATCH:-64} workers=${WORKERS:-6})"
  # The CT LOAD (~30s/vol), not the GPU, is the bottleneck -> WORKERS CPU prefetch
  # threads keep the GPU fed (big speedup). batch-size 64 collapses the 44
  # forwards/vol to 11. -u = unbuffered so progress shows live in the log.
  # Tune: BATCH (32 on OOM / 128 if memory free), WORKERS (up to ~#CPU cores).
  "${OL_VENV}/bin/python" -u "${HERE}/extract_organlens.py" \
      --cohort ctrate --ckpt "${OL_CKPT}" --ref "${REF_CACHE}" \
      --batch-size "${BATCH:-64}" --num-workers "${WORKERS:-6}" \
      ${ORGANS:+--organs ${ORGANS}} \
    || echo "  [warn] OrganLens extraction failed; leaderboard will run without it"
fi

EXTRA=""
[ -f "${OL_PT}" ] && EXTRA="--extra organlens=${OL_PT}"

banner "STEP 3  leakage-free CT-RATE leaderboard (probe + knn) ${EXTRA:+(+OrganLens)}"
"${VENV}" "${HERE}/compare_encoders.py" --cohorts ctrate --readout probe --n-boot 1000 ${EXTRA}
"${VENV}" "${HERE}/compare_encoders.py" --cohorts ctrate --readout knn   --n-boot 1000 ${EXTRA}

banner "STEP 4  final 18-label probe for decided encoder = ${ENCODER}"
"${VENV}" "${HERE}/linear_probe_ctrate.py" run --model "${ENCODER}" --n-boot 1000

banner "STEP 5  regenerate RESULTS.md"
"${VENV}" "${HERE}/make_results_md.py"

banner "DONE"
echo "  leaderboard : ${HERE}/results/encoder_leaderboard.md"
echo "  probe       : ${HERE}/results/probe_${ENCODER}.json"
echo "  summary     : ${HERE}/results/RESULTS.md"
echo
echo "  FAIR OrganLens decision also needs the HELD-OUT cohorts. Once the"
echo "  probe_bench datasets.py id->path mapping is wired into extract_organlens.py"
echo "  for radchest/inhouse, run:"
echo "    ${OL_VENV}/bin/python extract_organlens.py --cohort radchest --ckpt ${OL_CKPT} --ref .../colipri-crm_radchest.pt"
echo "    ${OL_VENV}/bin/python extract_organlens.py --cohort inhouse      --ckpt ${OL_CKPT} --ref .../colipri-crm_inhouse.pt"
echo "    ${VENV} compare_encoders.py --cohorts ctrate radchest inhouse --extra organlens=<per-cohort .pt>"
