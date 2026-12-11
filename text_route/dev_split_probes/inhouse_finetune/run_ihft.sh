#!/usr/bin/env bash
# =====================================================================================================================
# In-house FINE-TUNED text writer with a finding probe fitted on the in-house TRAINING split (2026-12-08).
# The stored row (symbolic_lora_zfix) read worksheets whose 87-label findings came from a probe cross-fitted on the
# 2,953 test studies themselves. Here the probe and its thresholds see only the 3,038 training scans (2,119 patients,
# none in the test cohort); the writer (adapter lora2b_inhouse_de_fixed_zfix, sha256 pinned) and its decoding are unchanged.
# Fire and forget on ONE GPU (default GPU 0); every stage skips when its output is complete, so `start` resumes.
#
#   bash text_route/dev_split_probes/inhouse_finetune/run_ihft.sh start | status | stop        GPU=1 ... to use another GPU; SHARDS=3 writers
#   log: text_route/dev_split_probes/inhouse_finetune/logs/master.log
#
# Stages
#   1 smoke    16 test scans (both flip_z strata) through the NIfTI route vs their rows in the stored test cache:
#              min cosine >= 0.99, else stop (extract_ih.py --smoke)                                         GPU  ~5 min
#   2 extract  COLIPRI-CRM embeddings of the 3,038 training scans + their 87 labels (patients_train.csv) and patient
#              ids; anatomical gate on every input (extract_ih.py)                                         GPU  ~75 min
#   3 fit      87-label probe + per-class F1-optimal thresholds on training out-of-fold predictions, applied to the
#              stored test embeddings (../fit_probe.py, the recipe of every devprobe probe)                 CPU  minutes
#   4 records  test worksheets with the new classifier block (build_ft_records.py; geometry unchanged)       CPU  ~1 min
#   5 writer   gen_german.py with the in-house adapter, stored decoding (batch 8, max-new 768, sampled, no-repeat 3),
#              SHARDS processes on the GPU                                                                  GPU  ~1.5-2.5 h
#   6 stage    ../stage_arm.py (new stem symbolic_lora_trainprobe)                                          CPU
#   7 score    score.sh ih_stage ih_rate87 ih_labels ih_loc ih_paper ih_ctfb on GPU $GPU, then ../summarize.py GPU  ~45 min
# =====================================================================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; D="$(cd "$HERE/.." && pwd)"; R="$(cd "$D/../.." && pwd)"
LOG="$HERE/logs"; PIDF="$HERE/run.pid"; STEPF="$HERE/step"
PY_LEX=/workspace/.venvs/lexpert/bin/python
PY_EVAL=/workspace/code/.venv/bin/python
PYV="$R/.venv/bin/python"
SYM=/workspace/code/shared/segmentation_inhouse/symbolic
ADAPTER="$R/runs/symbolic_zfix/ckpt/lora2b_inhouse_de_fixed_zfix"
ADAPTER_SHA=a7b8a8b30f37dae84c0e30fee7b99d7a56c0f5782bbd36c28478d150cb688380
IH_EMB="${IM_DERIVED:-/workspace/data/inhouse/derived_inhouse_rerun}/zfix_sym/embeddings/colipri-crm_inhouse.pt"
TEST_MAN="$R/runs/symbolic_zfix/inhouse/manifest_test_zfix.csv"
SCORE="$R/baselines/inhouse_rerun/scoring/score.sh"
GPU=${GPU:-0}; SHARDS=${SHARDS:-3}
STEM=symbolic_lora_trainprobe
REC="$HERE/records_test_fixed_trainprobe"; OUTR="$HERE/reports/$STEM"

say(){ echo "[$(date '+%F %T')] $*"; }
step(){ echo "$*" > "$STEPF"; say "== $*"; }
nfiles(){ ls "$1" 2>/dev/null | grep -E '\.(json|txt)$' | grep -vcE '^_summary'; }
gpu_free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | head -1 | tr -dc '0-9'; }
wait_gpu(){ local t=0; until [ "$(gpu_free_mib "$1")" -ge "$2" ] 2>/dev/null; do
  [ $((t % 600)) -eq 0 ] && say "waiting for ${2} MiB free on GPU $1 (free $(gpu_free_mib "$1"))"; sleep 60; t=$((t + 60)); done; }
export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MPLCONFIGDIR="$HERE/tmp/mpl" TMPDIR="$HERE/tmp" OMP_NUM_THREADS=8

case "${1:-}" in
  status)
    echo "step: $(cat "$STEPF" 2>/dev/null)"
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "running (pgid $(cat "$PIDF"))"; else echo "not running"; fi
    echo "train embeddings: $([ -s "$HERE/emb/train_ras.pt" ] && echo done || echo missing)   reports: $(nfiles "$OUTR")/2953"
    tail -n 6 "$LOG/master.log" 2>/dev/null; exit 0 ;;
  stop)
    if [ -f "$PIDF" ]; then kill -TERM -- "-$(cat "$PIDF")" 2>/dev/null; sleep 3; kill -KILL -- "-$(cat "$PIDF")" 2>/dev/null; fi
    rm -f "$PIDF"; echo stopped > "$STEPF"; echo stopped; exit 0 ;;
  start)
    mkdir -p "$LOG" "$HERE/tmp/mpl"
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "already running"; exit 1; fi
    nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU visible: run this on the GPU host" >&2; exit 1; }
    setsid nohup bash "$0" _main >> "$LOG/master.log" 2>&1 < /dev/null &
    echo $! > "$PIDF"; echo "started on GPU $GPU (pgid $!). status: bash $0 status   log: $LOG/master.log"; exit 0 ;;
  _main) ;;
  *) sed -n '2,26p' "$0"; exit 2 ;;
esac

trap 'say "exit (step: $(cat "$STEPF" 2>/dev/null))"' EXIT
cd "$HERE"
say "=== ihft start (GPU $GPU, $SHARDS writer shards)"
fail(){ say "!! $*"; rm -f "$PIDF"; exit 1; }

step "1 smoke"
if ! grep -q '"passed": true' emb/smoke.json 2>/dev/null; then
  wait_gpu "$GPU" 8000
  CUDA_VISIBLE_DEVICES=$GPU "$PY_LEX" extract_ih.py --smoke 16 --test-manifest "$TEST_MAN" --ref "$IH_EMB" \
    --table zfix_all.tsv --out emb/smoke.pt > "$LOG/smoke.log" 2>&1 || fail "smoke failed: the NIfTI route does not reproduce the stored test embeddings (see $LOG/smoke.log, emb/smoke.json)"
fi
say "smoke: $(python3 -c "import json;d=json.load(open('emb/smoke.json'));print('min cosine %.4f, median %.4f' % (d['min_cosine'], d['median_cosine']))")"

step "2 extract (3,038 training scans)"
if [ ! -s emb/train_ras.pt ]; then
  wait_gpu "$GPU" 8000
  CUDA_VISIBLE_DEVICES=$GPU "$PY_LEX" extract_ih.py --ids train_ids.csv --table zfix_all.tsv --out emb/train_ras.pt \
    > "$LOG/extract_train.log" 2>&1 || fail "extract failed (see $LOG/extract_train.log)"
fi

step "3 fit"
if [ ! -s probe/probe_inhouse.npz ]; then
  "$PY_LEX" "$D/fit_probe.py" --dev-emb emb/train_ras.pt --dev-ids train_ids.csv --out probe \
    --target "inhouse=$IH_EMB" > "$LOG/fit.log" 2>&1 || fail "fit failed (see $LOG/fit.log)"
fi
say "fit: $(tail -n 1 "$LOG/fit.log" 2>/dev/null)"

step "4 records"
[ -d "$REC" ] || "$PY_EVAL" build_ft_records.py --probe probe/probe_inhouse.npz --thr probe/thresholds.json --out "$REC" \
  > "$LOG/records.log" 2>&1 || fail "records failed (see $LOG/records.log)"
[ "$(nfiles "$REC")" -ge 2953 ] || fail "records: $(nfiles "$REC")/2953"

step "5 writer ($SHARDS shards on GPU $GPU)"
if [ "$(nfiles "$OUTR")" -lt 2953 ]; then
  [ "$(sha256sum "$ADAPTER/adapter_model.safetensors" | cut -c1-64)" = "$ADAPTER_SHA" ] || fail "adapter sha256 changed"
  mkdir -p "$OUTR"
  for i in $(seq 0 $((SHARDS - 1))); do
    wait_gpu "$GPU" 16000
    ( cd "$SYM" && CUDA_VISIBLE_DEVICES=$GPU "$PY_EVAL" gen_german.py --base Qwen/Qwen3.5-2B-Base --adapter "$ADAPTER" \
        --records "$REC" --out "$OUTR" --skip-existing --batch-size 8 --max-new 768 --sample --no-repeat-ngram 3 \
        --shard "$i" --num-shards "$SHARDS" ) > "$LOG/gen_s$i.log" 2>&1 &
    sleep 120                                  # let this shard load before the next one checks free memory
  done
  wait
fi
[ "$(nfiles "$OUTR")" -ge 2953 ] || fail "writer: $(nfiles "$OUTR")/2953 reports (see $LOG/gen_s*.log); start again to resume"

step "6 stage"
( cd "$D" && "$PY_EVAL" stage_arm.py inhouse "$STEM" "$OUTR" \
    writer="in-house LoRA lora2b_inhouse_de_fixed_zfix (DE), in-house training-split probe" worksheets="$REC" ) \
  > "$LOG/stage.log" 2>&1 || fail "stage failed (see $LOG/stage.log)"

step "7 score (GPU $GPU)"
sc(){ local src="$R/runs/external_baselines/inhouse/$STEM"
  SCORING_SRC="$src" SCORING_DISPLAY="Trained writer, in-house FT (train probe)" GPUS="$GPU" bash "$SCORE" done "$1" "$STEM" >/dev/null 2>&1 && return 0
  say "score $1"
  SCORING_SRC="$src" SCORING_DISPLAY="Trained writer, in-house FT (train probe)" GPUS="$GPU" bash "$SCORE" run "$1" "$STEM" \
    >> "$LOG/score.log" 2>&1 || fail "$1 failed (see $LOG/score.log)"; }
for g in ih_stage ih_rate87 ih_labels ih_loc ih_paper ih_ctfb; do sc $g; done
( cd "$D" && "$PYV" summarize.py > "$LOG/summary.txt" 2>&1 ) && say "summary: $LOG/summary.txt" || say "!! summarize.py (run it by hand)"
step "done"
rm -f "$PIDF"
