#!/usr/bin/env bash
# =====================================================================================================================
# Text route with DEV-fitted finding probes: no probe or threshold is fitted on a test cohort.
# Fire and forget on the GPU host (GPUs 2 and 3 only); every stage skips when its output is complete, so `start`
# resumes after a stop or a failure.
#
#   bash text_route/dev_split_probes/run_devprobe.sh start        (detaches; log: text_route/dev_split_probes/logs/master.log)
#   bash text_route/dev_split_probes/run_devprobe.sh status
#   bash text_route/dev_split_probes/run_devprobe.sh stop
#   RADMATCH=1 bash text_route/dev_split_probes/run_devprobe.sh start     also runs RadMatch on the 3 new CT-RATE arms (~3.5 h)
#   COHORT=all bash text_route/dev_split_probes/run_devprobe.sh start     CT-RATE first, then the in-house arms (default: COHORT=ctrate)
#
# Stages
#   1 extract  COLIPRI-CRM dev embeddings (1,212 dev volumes of the text-route writer's split, 998 patients):
#              stored path (as the CT-RATE val cache) and ras path (orientation-corrected, as the in-house zfix
#              embeddings). Skipped if emb/dev_<v>.pt exists; merged from 4 CPU shards if those exist; else GPU 2 / 3.
#   2 fit      18-label probe + per-class F1-optimal thresholds on dev OOF (fit_probe.py); stored -> CT-RATE test,
#              ras -> in-house test (zfix embeddings: the "as trained on CT-RATE" setting)                     CPU
#   3 records  worksheets with the new classifier block (build_records.py; geometry unchanged)                CPU
#   4 template CT-RATE + in-house (render_template.py = build_raw_loc --no-lobes with the dev thresholds)     CPU
#   5 writers  GPU 2: CT-RATE trained writer (LoRA n22914 adapter, inference only), then in-house shards
#              GPU 3: CT-RATE prompted writer (vLLM, informed, 3 exemplars), then in-house shards
#              in-house: CT-RATE trained writer (EN, as trained on CT-RATE) and German prompted writer, 2 shards each
#   6 stage    export + scoring hand-off (stage_arm.py)                                                        CPU
#   7 score    baselines/inhouse_rerun/scoring/score.sh with GPUS=2,3:
#              CT-RATE ct_stage ct_cpu ct_loc ct_paper (+ chunk-union RadBERT for the two writers) ct_ctfb
#              in-house ih_stage ih_rate87 ih_labels ih_ctfb ih_loc ih_paper
#   8 radmatch optional (RADMATCH=1): RadMatch on the 3 new CT-RATE arms (3 x 1,564 pairs), own OUT, port 18400
#
# New stems (never stored rows):  CT-RATE  sym_raw_devprobe  sym_prompt_2b_devprobe  sym_lora2b_clf_n22914_devprobe
#                                 in-house symbolic_raw_devprobe  symbolic_prompt_devprobe  symbolic_ctrate_noft_devprobe
# Writes only under text_route/dev_split_probes/, the new stems' dirs in runs/external_baselines/{ctrate,inhouse}/, the scoring's own
# per-stem dirs, and (score.sh ih_stage) the rate_de/arms/<new stem>.csv.
# =====================================================================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; R="$(cd "$HERE/../.." && pwd)"
LOG="$HERE/logs"; PIDF="$HERE/run.pid"; STEPF="$HERE/step"
PY_LEX=/workspace/.venvs/lexpert/bin/python
PY_EVAL=/workspace/code/.venv/bin/python
PYV="$R/.venv/bin/python"
RG=/workspace/code; RW="$RG/evaluation/report_writer"
SYM=/workspace/code/shared/segmentation_inhouse/symbolic
BASE_2B=Qwen/Qwen3.5-2B-Base
ADAPTER="$R/runs/symbolic_ofix/ckpt/lora2b_clf_n22914_ofix"
VAL_EMB=/workspace/data/ct_rate_embeddings/colipri-crm_ctrate.pt
IH_EMB="${IM_DERIVED:-/workspace/data/inhouse/derived_inhouse_rerun}/zfix_sym/embeddings/colipri-crm_inhouse.pt"
CT_SRC="$R/runs/symbolic_ofix/ctrate/records_val"
IH_SRC="$R/runs/symbolic_zfix/inhouse/records_test_fixed"
SCORE="$R/baselines/inhouse_rerun/scoring/score.sh"
G1=${GPU_A:-2}; G2=${GPU_B:-3}
GALL=${GPUS_ALL:-$G1,$G2}   # scoring (CT-FineBench judge) and RadMatch; GPUS_ALL=0,1,2,3 uses all four
COHORT=${COHORT:-ctrate}   # ctrate (default) | all (CT-RATE first, then in-house)
CT_STEMS="sym_raw_devprobe sym_prompt_2b_devprobe sym_lora2b_clf_n22914_devprobe"
IH_STEMS="symbolic_raw_devprobe symbolic_ctrate_noft_devprobe symbolic_prompt_devprobe"

say(){ echo "[$(date '+%F %T')] $*"; }
step(){ echo "$*" > "$STEPF"; say "== $*"; }
nfiles(){ ls "$1" 2>/dev/null | grep -E '\.(json|txt)$' | grep -vcE '^_summary\.json$'; }   # in-house accnrs may start with _
gpu_free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$1" 2>/dev/null | head -1 | tr -dc '0-9'; }
wait_gpu(){   # gpu MiB: wait until that much is free on the GPU (other jobs of ours may share it)
  local t=0; until [ "$(gpu_free_mib "$1")" -ge "$2" ] 2>/dev/null; do
    [ $((t % 600)) -eq 0 ] && say "waiting for ${2} MiB free on GPU $1 (free $(gpu_free_mib "$1"))"; sleep 60; t=$((t + 60)); done; }
export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MPLCONFIGDIR="$HERE/tmp/mpl" TMPDIR="$HERE/tmp"

case "${1:-}" in
  status)
    echo "step: $(cat "$STEPF" 2>/dev/null)"
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "running (pgid $(cat "$PIDF"))"; else echo "not running"; fi
    for v in stored ras; do printf "emb dev_%s: %s\n" $v "$([ -s "$HERE/emb/dev_$v.pt" ] && echo done || echo missing)"; done
    for d in reports/ctrate/sym_lora2b_clf_n22914_devprobe reports/ctrate/sym_prompt_2b_devprobe \
             reports/inhouse/ctrate_s0 reports/inhouse/ctrate_s1 reports/inhouse/prompt_s0 reports/inhouse/prompt_s1; do
      printf "%-48s %s\n" "$d" "$(nfiles "$HERE/$d")"; done
    for s in $CT_STEMS; do for g in ct_stage ct_cpu ct_loc ct_paper ct_ctfb; do
      SCORING_SRC="$R/runs/external_baselines/ctrate/$s" bash "$SCORE" done $g $s >/dev/null 2>&1 && printf "%s %s ok\n" $s $g; done; done
    for s in $IH_STEMS; do for g in ih_stage ih_rate87 ih_labels ih_ctfb ih_loc ih_paper; do
      SCORING_SRC="$R/runs/external_baselines/inhouse/$s" bash "$SCORE" done $g $s >/dev/null 2>&1 && printf "%s %s ok\n" $s $g; done; done
    tail -n 8 "$LOG/master.log" 2>/dev/null
    exit 0 ;;
  stop)
    if [ -f "$PIDF" ]; then kill -TERM -- "-$(cat "$PIDF")" 2>/dev/null; sleep 3; kill -KILL -- "-$(cat "$PIDF")" 2>/dev/null; fi
    pkill -f "served-model-name qwen2b_devprobe" 2>/dev/null; rm -f "$PIDF"; echo stopped > "$STEPF"; echo stopped; exit 0 ;;
  start)
    mkdir -p "$LOG" "$HERE/tmp/mpl"
    if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "already running"; exit 1; fi
    nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU visible: run this on the GPU host" >&2; exit 1; }
    setsid nohup bash "$0" _main >> "$LOG/master.log" 2>&1 < /dev/null &
    echo $! > "$PIDF"; echo "started (pgid $!). status: bash $0 status   log: $LOG/master.log"; exit 0 ;;
  _main) ;;
  *) sed -n '2,32p' "$0"; exit 2 ;;
esac

trap 'say "exit (step: $(cat "$STEPF" 2>/dev/null))"' EXIT
cd "$HERE"
say "=== devprobe start (GPUs $G1,$G2; scoring + RadMatch on $GALL; COHORT=$COHORT; RADMATCH=${RADMATCH:-0})"

# ------------------------------------------------------------------ helpers
ext_gpu(){ # variant gpu
  local v=$1 g=$2
  wait_gpu "$g" 16000
  CUDA_VISIBLE_DEVICES=$g DEVPROBE_LOADER_WORKERS=8 "$PY_LEX" extract_dev.py --variant "$v" --ids dev_ids.csv \
    --out "emb/dev_$v.pt" > "$LOG/extract_$v.log" 2>&1 || { say "!! extract $v failed (see $LOG/extract_$v.log)"; return 1; }
}
emb(){ # variant gpu: exists | merge the 4 CPU shards | extract on the GPU
  local v=$1 g=$2
  if [ -s "emb/dev_$v.pt" ]; then say "emb dev_$v: exists"
  elif [ "$(ls emb/shards/dev_${v}_s?.pt 2>/dev/null | wc -l)" -eq 4 ]; then "$PY_LEX" merge_shards.py "$v"
  else say "emb dev_$v: GPU $g"; ext_gpu "$v" "$g"; fi
  [ -s "emb/dev_$v.pt" ]
}
lora_gen(){   # gpu records out log
  wait_gpu "$1" 22000
  ( cd "$RW" && CUDA_VISIBLE_DEVICES=$1 "$PY_EVAL" eval_lora_gate.py --base "$BASE_2B" --adapter "$ADAPTER" --records "$2" \
      --all-records --batch-size 16 --skip-existing --out "$3" ) > "$4" 2>&1
}
german_gen(){ # gpu records out log
  wait_gpu "$1" 22000
  ( cd "$SYM" && CUDA_VISIBLE_DEVICES=$1 "$PY_EVAL" gen_german.py --base "$BASE_2B" --adapter none --records "$2" --out "$3" \
      --skip-existing --batch-size 16 --max-new 1024 --sample --no-repeat-ngram 3 ) > "$4" 2>&1
}
prompt_ct(){  # gpu: vLLM server for Qwen3.5-2B (instruct, as stored) + writer.py informed with 3 exemplars
  local g=$1 port=8031 out="$HERE/reports/ctrate/sym_prompt_2b_devprobe"
  [ "$(nfiles "$out")" -ge 1564 ] && return 0
  wait_gpu "$g" 36000
  MODEL="Qwen/Qwen3.5-2B" SERVED=qwen2b_devprobe GPU="$g" PORT=$port GPU_MEM_UTIL=0.35 \
    setsid nohup bash "$RG/scripts/serve_qwen.sh" > "$LOG/serve_prompt.log" 2>&1 &
  local sp=$!
  for _ in $(seq 1 120); do curl -sf "localhost:$port/v1/models" >/dev/null 2>&1 && break; sleep 10; done
  ( cd "$RW" && "$PY_EVAL" writer.py --backend vllm --base-url "http://localhost:$port/v1" --model qwen2b_devprobe \
      --mode informed --records "$HERE/ctrate/records_val_fixed_devprobe" --out "$out" --exemplars 3 --workers 32 \
      --skip-existing ) > "$LOG/gen_prompt_ct.log" 2>&1 || say "!! prompt ct gen failed"
  kill -- -"$sp" 2>/dev/null; pkill -f "served-model-name qwen2b_devprobe" 2>/dev/null; sleep 20
}
sc(){ # ds stage stem display
  local src="$R/runs/external_baselines/$1/$3"
  SCORING_SRC="$src" SCORING_DISPLAY="$4" GPUS="$GALL" bash "$SCORE" done "$2" "$3" >/dev/null 2>&1 && return 0
  say "score $2 $3"
  SCORING_SRC="$src" SCORING_DISPLAY="$4" GPUS="$GALL" bash "$SCORE" run "$2" "$3" >> "$LOG/score_$3.log" 2>&1 ||
    { say "!! $2 $3 failed (see $LOG/score_$3.log)"; return 1; }
}
declare -A DISP=([sym_raw_devprobe]="Template (dev probe)" [sym_prompt_2b_devprobe]="Prompted writer (dev probe)"
  [sym_lora2b_clf_n22914_devprobe]="Trained writer (dev probe)" [symbolic_raw_devprobe]="Template (dev probe)"
  [symbolic_ctrate_noft_devprobe]="Trained writer (dev probe)" [symbolic_prompt_devprobe]="Prompted writer (dev probe)")

# ================================================================== CT-RATE (always first)
step "ct 1 extract"; emb stored "$G1" || { say "!! dev_stored embeddings missing"; exit 1; }
step "ct 2 fit"
[ -s probes/stored/probe_ctrate_val.npz ] || "$PY_LEX" fit_probe.py --dev-emb emb/dev_stored.pt --dev-ids dev_ids.csv \
  --out probes/stored --target "ctrate_val=$VAL_EMB:dedup" > "$LOG/fit_stored.log" 2>&1 || { say "!! fit stored"; exit 1; }
step "ct 3 records + template"
[ "$(nfiles ctrate/records_val_fixed_devprobe)" -ge 1564 ] || "$PY_EVAL" build_records.py --mode ctrate --src "$CT_SRC" \
  --probe probes/stored/probe_ctrate_val.npz --thr probes/stored/thresholds.json --base ctrate/records_val_devprobe \
  --fixed ctrate/records_val_fixed_devprobe > "$LOG/records_ct.log" 2>&1 || { say "!! records ctrate"; exit 1; }
[ -s reports/ctrate/sym_raw_devprobe/reports.csv ] || "$PY_EVAL" render_template.py --thr probes/stored/thresholds.json \
  --records ctrate/records_val_devprobe --out reports/ctrate/sym_raw_devprobe > "$LOG/template_ct.log" 2>&1 || exit 1
step "ct 4 writers (GPU $G1 trained writer, GPU $G2 prompted writer)"
( out="$HERE/reports/ctrate/sym_lora2b_clf_n22914_devprobe"
  [ "$(nfiles "$out")" -ge 1564 ] || lora_gen "$G1" "$HERE/ctrate/records_val_fixed_devprobe" "$out" "$LOG/gen_lora_ct.log" ||
    say "!! lora ct gen failed" ) &
LA=$!
( prompt_ct "$G2" ) &
LB=$!
wait "$LA"; wait "$LB"
say "generated: ct lora $(nfiles reports/ctrate/sym_lora2b_clf_n22914_devprobe)/1564, ct prompt $(nfiles reports/ctrate/sym_prompt_2b_devprobe)/1564"
step "ct 5 stage"
"$PY_EVAL" stage_arm.py ctrate sym_raw_devprobe reports/ctrate/sym_raw_devprobe writer="template, dev probe" \
  worksheets=ctrate/records_val_devprobe || exit 1
"$PY_EVAL" stage_arm.py ctrate sym_prompt_2b_devprobe reports/ctrate/sym_prompt_2b_devprobe \
  writer="prompt Qwen3.5-2B (informed, 3 exemplars), dev probe" worksheets=ctrate/records_val_fixed_devprobe || exit 1
"$PY_EVAL" stage_arm.py ctrate sym_lora2b_clf_n22914_devprobe reports/ctrate/sym_lora2b_clf_n22914_devprobe \
  writer="LoRA n22914 (stored adapter), dev probe" worksheets=ctrate/records_val_fixed_devprobe adapter="$ADAPTER" || exit 1
step "ct 6 score"
for s in $CT_STEMS; do for g in ct_stage ct_cpu ct_loc ct_paper; do sc ctrate $g $s "${DISP[$s]}"; done; done
for s in sym_prompt_2b_devprobe sym_lora2b_clf_n22914_devprobe; do       # chunk-union labels, as the paper's tables
  mkdir -p ci; ln -sfn "$R/evaluation/scores/ci_ctrate_missing_$s" "ci/$s"
  [ -s "ci/$s/bootstrap/classification_ci_chunk.json" ] || CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 "$PYV" \
    "$R/evaluation/scores/score_chunk_arms.py" "$HERE/ci/$s" >> "$LOG/score_$s.log" 2>&1 || say "!! chunk $s"
done
for s in $CT_STEMS; do sc ctrate ct_ctfb $s "${DISP[$s]}"; done
"$PYV" summarize.py > "$LOG/summary.txt" 2>&1 && say "summary: $LOG/summary.txt" || say "!! summarize.py (run it by hand)"

# ------------------------------------------------------------------ CT-RATE RadMatch (optional)
if [ "${RADMATCH:-0}" = 1 ]; then
  step "ct 7 radmatch"
  mkdir -p radmatch
  "$PY_EVAL" radmatch_inputs.py radmatch/inputs.jsonl \
    "Sym. template (dev probe)=$R/runs/external_baselines/ctrate/sym_raw_devprobe/reports.csv" \
    "Sym. prompted writer (dev probe)=$R/runs/external_baselines/ctrate/sym_prompt_2b_devprobe/reports.csv" \
    "Sym. trained writer (dev probe)=$R/runs/external_baselines/ctrate/sym_lora2b_clf_n22914_devprobe/reports.csv" || exit 1
  OUT="$HERE/radmatch" INPUTS="$HERE/radmatch/inputs.jsonl" GPUS="$GALL" SCOPE=obs+control PORT0=18400 \
    bash "$R/evaluation/radmatch/run_radmatch.sh" _main >> "$LOG/radmatch.log" 2>&1 || say "!! radmatch"
  python3 "$R/evaluation/radmatch/score_radmatch.py" --inputs "$HERE/radmatch/inputs.jsonl" --run "$HERE/radmatch" \
    --scope obs+control >> "$LOG/radmatch.log" 2>&1 || say "!! score_radmatch (see $LOG/radmatch.log)"
fi

# ================================================================== in-house (optional: COHORT=all)
if [ "$COHORT" = all ]; then
  step "ih 1 extract"; emb ras "$G2" || { say "!! dev_ras embeddings missing"; exit 1; }
  step "ih 2 fit"
  [ -s probes/ras/probe_inhouse.npz ] || "$PY_LEX" fit_probe.py --dev-emb emb/dev_ras.pt --dev-ids dev_ids.csv \
    --out probes/ras --target "inhouse=$IH_EMB" > "$LOG/fit_ras.log" 2>&1 || { say "!! fit ras (in-house embeddings at $IH_EMB?)"; exit 1; }
  step "ih 3 records + template"
  [ "$(nfiles inhouse/records_test_fixed_devprobe)" -ge 2953 ] || "$PY_EVAL" build_records.py --mode inhouse --src "$IH_SRC" \
    --probe probes/ras/probe_inhouse.npz --thr probes/ras/thresholds.json --base inhouse/records_test_devprobe \
    --fixed inhouse/records_test_fixed_devprobe > "$LOG/records_ih.log" 2>&1 || { say "!! records inhouse"; exit 1; }
  [ -s reports/inhouse/symbolic_raw_devprobe/reports.csv ] || "$PY_EVAL" render_template.py --thr probes/ras/thresholds.json \
    --records inhouse/records_test_devprobe --out reports/inhouse/symbolic_raw_devprobe > "$LOG/template_ih.log" 2>&1 || exit 1
  step "ih 4 writers (2 shards per GPU pair)"
  if [ ! -d inhouse/shards/0 ]; then "$PY_EVAL" - "$HERE/inhouse/records_test_fixed_devprobe" 2 <<'EOF' > "$LOG/shards.log" 2>&1
import os, sys, glob
src, n = sys.argv[1], int(sys.argv[2]); fs = sorted(glob.glob(os.path.join(src, "*.json"))); k = -(-len(fs) // n)
for i in range(n):
    d = f"inhouse/shards/{i}"; os.makedirs(d, exist_ok=True)
    for f in fs[i * k:(i + 1) * k]: os.symlink(os.path.abspath(f), os.path.join(d, os.path.basename(f)))
print(f"{len(fs)} records -> {n} shards of <= {k}")
EOF
  fi
  if [ "$(nfiles reports/inhouse/symbolic_ctrate_noft_devprobe)" -ge 2953 ] && [ "$(nfiles reports/inhouse/symbolic_prompt_devprobe)" -ge 2953 ]; then
    say "ih writers: all 2953 + 2953 reports exist, skipped"
  else
  ( lora_gen "$G1" "$HERE/inhouse/shards/0" "$HERE/reports/inhouse/ctrate_s0" "$LOG/gen_ctrate_ih_s0.log" &
    german_gen "$G1" "$HERE/inhouse/shards/0" "$HERE/reports/inhouse/prompt_s0" "$LOG/gen_prompt_ih_s0.log" &
    lora_gen "$G2" "$HERE/inhouse/shards/1" "$HERE/reports/inhouse/ctrate_s1" "$LOG/gen_ctrate_ih_s1.log" &
    german_gen "$G2" "$HERE/inhouse/shards/1" "$HERE/reports/inhouse/prompt_s1" "$LOG/gen_prompt_ih_s1.log" &
    wait )
  fi
  join_shards(){ mkdir -p "$2"; for d in $1; do find "$d" -maxdepth 1 \( -type f -o -type l \) \( -name '*.json' -o -name '*.txt' \) \
    ! -name '_summary.json' -exec cp -n {} "$2/" \; ; done; }
  join_shards "reports/inhouse/ctrate_s0 reports/inhouse/ctrate_s1" reports/inhouse/symbolic_ctrate_noft_devprobe
  join_shards "reports/inhouse/prompt_s0 reports/inhouse/prompt_s1" reports/inhouse/symbolic_prompt_devprobe
  say "generated: ih ctrate $(nfiles reports/inhouse/symbolic_ctrate_noft_devprobe)/2953, ih prompt $(nfiles reports/inhouse/symbolic_prompt_devprobe)/2953"
  step "ih 5 stage"
  "$PY_EVAL" stage_arm.py inhouse symbolic_raw_devprobe reports/inhouse/symbolic_raw_devprobe \
    writer="template, CT-RATE dev probe (ras)" worksheets=inhouse/records_test_devprobe || exit 1
  "$PY_EVAL" stage_arm.py inhouse symbolic_ctrate_noft_devprobe reports/inhouse/symbolic_ctrate_noft_devprobe \
    writer="CT-RATE LoRA n22914 (EN), CT-RATE dev probe (ras)" worksheets=inhouse/records_test_fixed_devprobe || exit 1
  "$PY_EVAL" stage_arm.py inhouse symbolic_prompt_devprobe reports/inhouse/symbolic_prompt_devprobe \
    writer="prompt 2B German, CT-RATE dev probe (ras)" worksheets=inhouse/records_test_fixed_devprobe || exit 1
  step "ih 6 score"
  for s in $IH_STEMS; do for g in ih_stage ih_rate87 ih_labels ih_loc ih_paper; do sc inhouse $g $s "${DISP[$s]}" || break; done; done
  for s in $IH_STEMS; do sc inhouse ih_ctfb $s "${DISP[$s]}"; done
  "$PYV" summarize.py > "$LOG/summary.txt" 2>&1 && say "summary: $LOG/summary.txt" || say "!! summarize.py (run it by hand)"
fi
step "done (COHORT=$COHORT)"
rm -f "$PIDF"
