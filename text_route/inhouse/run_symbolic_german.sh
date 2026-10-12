#!/usr/bin/env bash
# =============================================================================
# SYMBOLIC arm on the in-house(=CT) cohort, GERMAN output — two conditions in one run:
#   (1) NO fine-tune  = prompt-2B writer (the English winner) in German
#   (2) fine-tune     = LoRA-2B trained on (worksheet -> German befund)
# Reuses our seg masks. Worksheet = language-agnostic measurements; only output is German.
#
# CPU stages fail-fast BEFORE any GPU is touched (no GPU smoke tests). Every stage is
# resumable/skip-existing. Fire-and-forget:
#   nohup bash text_route/inhouse/run_symbolic_german.sh >~/inhouse_symbolic_de.out 2>&1 &
#
# Overrides: GPU=0  START_AT=records|sft|genprompt|train|genlora|score  SAMPLE=1
# =============================================================================
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

# ---- paths ----
RG=/workspace/code
RW="$RG/text_route/report_writer"; MB="$RG/shared/segmentation_toolbox"
PY="${PYTHON:-python}"          # torch+transformers+peft (train/gen/record)
LEXPY=python   # pandas+pyarrow (parquet read)
DATA="$HERE/data"; LOGD="$HERE/logs"; CKPT="$HERE/checkpoints"
mkdir -p "$DATA" "$LOGD" "$CKPT"

MAN_TRAIN="$RW/data/cohorts/inhouse_seg_manifest_train.csv"
MAN_TEST="$RW/data/cohorts/inhouse_seg_manifest.csv"
REC_TRAIN="$DATA/records_inhouse_train"; REC_TEST="$DATA/records_inhouse_test"
ML_TRAIN=/workspace/data/cache/vista_multilabels/inhouse_train
ML_TEST=/workspace/data/cache/vista_multilabels/inhouse_test
OUT_PROMPT="$DATA/reports_de_prompt"; OUT_LORA="$DATA/reports_de_lora"
ADAPTER="$CKPT/lora2b_inhouse_de"
BASE="${BASE:-Qwen/Qwen3.5-2B-Base}"
GPU="${GPU:-0}"; export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HOME="${HF_HOME:-/workspace/data/hf_cache}"
START_AT="${START_AT:-preflight}"
SAMPLE_FLAG=""; [ "${SAMPLE:-0}" = "1" ] && SAMPLE_FLAG="--sample"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # anti-fragmentation
TRAIN_BS="${TRAIN_BS:-1}"; TRAIN_ACCUM="${TRAIN_ACCUM:-16}"   # bs8 OOM'd on the 2B; bs1xaccum16 = same eff batch

say(){ echo "[symde $(date +%F' '%T)] $*"; }
order(){ case "$1" in preflight)echo 0;;targets)echo 1;;vista)echo 2;;records)echo 3;;\
sft)echo 4;;genprompt)echo 5;;train)echo 6;;genlora)echo 7;;score)echo 8;;esac; }
ge(){ [ "$(order "$1")" -ge "$(order "$START_AT")" ]; }

say "START (GPU=$GPU, base=$BASE, START_AT=$START_AT). Two German conditions: prompt + LoRA."

# ===== CPU PREFLIGHT (gates all GPU work) ====================================
if ge preflight; then
  say "preflight: Qwen CausalLM mapping + writer import"
  "$PY" - <<'PYEOF' || { say "PREFLIGHT FAILED"; exit 1; }
import sys
from transformers import AutoConfig
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as M
c=AutoConfig.from_pretrained("Qwen/Qwen3.5-2B-Base")
assert c.model_type in M, f"{c.model_type} not in CausalLM mapping"
sys.path.insert(0,"/workspace/code/shared/segmentation_toolbox")
sys.path.insert(0,"/workspace/code/text_route/report_writer")
import writer  # noqa
print("preflight OK:", c.model_type)
PYEOF
fi

# ===== 1. CPU: German targets + patients from parquet (probe_bench venv) =========
if ge targets; then
  say "targets: parquet -> befund + patients"
  "$LEXPY" "$HERE/extract_targets.py" --out "$DATA" || { say "targets FAILED"; exit 1; }
fi

# ===== 2. CPU: VISTA multilabel -> per-organ split into mask dirs ============
if ge vista; then
  say "vista-split: train"; "$PY" "$HERE/split_vista_all.py" --manifest "$MAN_TRAIN" --ml-root "$ML_TRAIN" || { say "vista train FAILED"; exit 1; }
  say "vista-split: test";  "$PY" "$HERE/split_vista_all.py" --manifest "$MAN_TEST"  --ml-root "$ML_TEST"  || { say "vista test FAILED"; exit 1; }
fi

# ===== 3. CPU: masks -> grounded records ====================================
if ge records; then
  say "records: train"; "$PY" "$RW/record.py" --manifest "$MAN_TRAIN" --out "$REC_TRAIN" --workers 36 || { say "records train FAILED"; exit 1; }
  say "records: test";  "$PY" "$RW/record.py" --manifest "$MAN_TEST"  --out "$REC_TEST"  --workers 36 || { say "records test FAILED"; exit 1; }
  # non-empty worksheet gate (fail before GPU if worksheets are empty)
  "$PY" - "$REC_TRAIN" <<'PYEOF' || { say "WORKSHEET GATE FAILED (empty)"; exit 1; }
import sys,glob,json,os
sys.path.insert(0,"/workspace/code/shared/segmentation_toolbox")
sys.path.insert(0,"/workspace/code/text_route/report_writer")
import writer as W
fs=sorted(glob.glob(os.path.join(sys.argv[1],"*.json")))[:50]
ne=sum(1 for p in fs if W.build_informed_worksheet(json.load(open(p))).strip())
print(f"worksheet gate: {ne}/{len(fs)} non-empty")
assert ne>=len(fs)//2, "too many empty worksheets"
PYEOF
fi

# ===== 4. CPU: dev split + German SFT pairs =================================
if ge sft; then
  say "dev-split (patient-grouped)"
  "$PY" "$HERE/make_dev_split.py" --patients "$DATA/patients_train.csv" --out "$DATA/dev_ids.csv" || { say "devsplit FAILED"; exit 1; }
  say "build German SFT pairs"
  "$PY" "$HERE/build_sft_pairs_de.py" --records "$REC_TRAIN" --targets "$DATA/targets_train.csv" \
      --dev-ids "$DATA/dev_ids.csv" --out-dir "$DATA/sft_de" || { say "sft FAILED"; exit 1; }
fi

# ===== 5. GPU: NO-FT German generation (prompt writer) on TEST ==============
if ge genprompt; then
  say "GEN no-FT (prompt) -> $OUT_PROMPT"
  "$PY" "$HERE/gen_german.py" --base "$BASE" --adapter none --records "$REC_TEST" \
      --out "$OUT_PROMPT" --skip-existing $SAMPLE_FLAG || { say "genprompt FAILED"; exit 1; }
fi

# ===== 6. GPU: LoRA fine-tune on German pairs ===============================
if ge train; then
  say "TRAIN LoRA-2B on German pairs -> $ADAPTER"
  ( cd "$RW" && "$PY" train/train_lora.py --model "$BASE" \
      --train "$DATA/sft_de/train_de.jsonl" --dev "$DATA/sft_de/dev_de.jsonl" \
      --out "$ADAPTER" --r 16 --alpha 32 --epochs 3 --bs "$TRAIN_BS" --grad-accum "$TRAIN_ACCUM" ) \
    || { say "train FAILED"; exit 1; }
fi

# ===== 7. GPU: FT German generation on TEST ================================
if ge genlora; then
  say "GEN fine-tuned (LoRA) -> $OUT_LORA"
  "$PY" "$HERE/gen_german.py" --base "$BASE" --adapter "$ADAPTER" --records "$REC_TEST" \
      --out "$OUT_LORA" --skip-existing $SAMPLE_FLAG || { say "genlora FAILED"; exit 1; }
fi

# ===== 8. CPU: quick comparison summary (diversity + measurement emit) ======
if ge score; then
  say "summary: prompt vs LoRA"
  "$PY" - "$OUT_PROMPT" "$OUT_LORA" <<'PYEOF' || true
import sys,glob,json,os,re
NUM=re.compile(r'\d+[.,]?\d*\s*(mm|cm|ml)', re.I)
for d in sys.argv[1:]:
    fs=glob.glob(os.path.join(d,"*.json"))
    reps=[json.load(open(p)).get("report","") for p in fs]
    uniq=len({r.strip() for r in reps if r.strip()})
    emit=sum(len(NUM.findall(r)) for r in reps)
    avg=sum(len(r.split()) for r in reps)/max(1,len(reps))
    print(f"{os.path.basename(d)}: n={len(reps)} unique={uniq} "
          f"({100*uniq/max(1,len(reps)):.0f}%) meas_tokens={emit} avg_words={avg:.0f}")
PYEOF
fi

say "DONE. reports: $OUT_PROMPT (no-FT) + $OUT_LORA (fine-tuned). logs under $LOGD"
