#!/usr/bin/env bash
# =====================================================================================================================
# Fire-and-forget: re-run the VISTA symbolic arms on ORIENTATION-FIXED worksheets (CT-RATE stage 1 + in-house records).
#
#   bash /workspace/code/text_route/pipeline/run_symbolic_ofix.sh            # launch (detached)
#   bash .../run_symbolic_ofix.sh status | stop
#
# Bug: LUNA16 nodule masks are RAS, CT / VISTA lobes / TS effusion LPS (CT-RATE); the geometry engine combines arrays by
# index, so nodule lobe/side/HU features were read at the mirror image (in-house: same mask pipeline). Fix = every mask +
# CT reoriented/resampled to the CT grid (rebuild_records.py). Everything else is the original recipe, unchanged.
#
# Outputs (one place, old results untouched; every arm name ends in _ofix):
#   runs/symbolic_ofix/{ctrate,inhouse}/records_*   worksheets      runs/symbolic_ofix/reports/<ds>/<arm>/ + <arm>.csv
#   runs/symbolic_ofix/ckpt/<tag>/                  LoRA adapters   runs/symbolic_ofix/index.json + README.md (registry)
#   runs/symbolic_ofix/logs/                        logs
# Stages (each skips if its output exists):
#   CPU (start now):   ct val records (copied from the sandbox rebuild) | ct train records (~2-3 h) | in-house test+train
#                      records | ct val fixed thresholds | ct raw arm
#   GPU (after the in-house-baseline chain + its scoring release the GPUs; one lane per GPU):
#     lane 0: lora n22914 (full SFT)   lane 1: lora n12000 -> lora 736 (clf) -> lora 736 scoped
#     lane 2: lora n6000 -> n2884      lane 3: prompt 2B (val only, starts first)
#   finally: stage2_symbolic_ofix.sh (in-house arms + scoring) if present.
# =====================================================================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
ROOT="$REPO/runs/symbolic_ofix"; LOG="$ROOT/logs"
RG=/workspace/code; RW="$RG/text_route/report_writer"; PY="${PYTHON:-python}"
VD_OLD=/workspace/code/text_route/vista_worksheets/value_dump
MV=/workspace/data/ct_rate/masks_symbolic_vista/manifest_val.csv
MT=/workspace/data/ct_rate/masks_symbolic_vista/manifest_train.csv
MI_TEST="$RW/data/cohorts/inhouse_seg_manifest.csv"; MI_TRAIN="$RW/data/cohorts/inhouse_seg_manifest_train.csv"
MODEL="Qwen/Qwen3.5-2B-Base"; GENBATCH="${GENBATCH:-16}"; TRAIN_WORKERS="${TRAIN_WORKERS:-160}"
CT="$ROOT/ctrate"; IH="$ROOT/inhouse"; REP="$ROOT/reports"; CK="$ROOT/ckpt"
say() { echo "[$(date '+%F %T')] $*"; }

case "${1:-}" in
  status)
    tail -n 25 "$LOG/master.log"; echo "--- index"; python3 -c "import json;d=json.load(open('$ROOT/index.json'))
[print(f'{ds:8s} {a:34s} n={e[\"n_reports\"]:5d} {e[\"updated\"]}') for ds,v in d.items() for a,e in v.items()]" 2>/dev/null
    exit 0 ;;
  stop)
    pkill -f "run_symbolic_ofix.sh --foreground"; pkill -f "symbolic_loc/rebuild_records.py"; pkill -f "train/train_lora.py --model $MODEL"
    pkill -f "eval_lora_gate.py --base $MODEL"; pkill -f "served-model-name qwen2b_ofix"; echo stopped; exit 0 ;;
  --foreground) ;;
  *)
    mkdir -p "$LOG"
    setsid nohup bash "$0" --foreground >> "$LOG/master.log" 2>&1 < /dev/null &
    echo "started (pid $!). Log: tail -f $LOG/master.log   status: bash $0 status"; exit 0 ;;
esac

mkdir -p "$CT" "$IH" "$REP/ctrate" "$REP/inhouse" "$CK" "$LOG"
CACHE=/workspace/.cache
export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME="$CACHE" TMPDIR="$CACHE/tmp" \
       MPLCONFIGDIR="$CACHE/mpl" TRITON_CACHE_DIR="$CACHE/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
nrec() { ls "$1" 2>/dev/null | grep -c '\.json$'; }
export_arm() {  # ds arm dir key=val...
  "$PY" "$HERE/export_reports.py" "$ROOT" "$@" >> "$LOG/master.log" 2>&1 || say "!! export failed: $2"
}
rebuild() {     # manifest out_dir log [extra record.py args]
  local man=$1 out=$2 lg=$3; shift 3
  OMP_NUM_THREADS=2 "$PY" -u "$HERE/rebuild_records.py" --manifest "$man" --out "$out" --workers "${W:-128}" "$@" \
    > "$LOG/$lg.log" 2>&1
}

say "=== symbolic_ofix stage 1 start (ROOT=$ROOT)"
# ---------------------------------------------------------------- CPU: worksheets
if [ "$(nrec "$CT/records_val")" -lt 1564 ]; then
  if [ "$(nrec "$HERE/records_vista_val_orientfix")" -ge 1564 ]; then
    say "ct val records: copy the sandbox rebuild"; mkdir -p "$CT/records_val"; cp "$HERE/records_vista_val_orientfix/"*.json "$CT/records_val/"
  else
    say "ct val records: rebuild"; W=128 rebuild "$MV" "$CT/records_val" rebuild_ct_val
  fi
fi
say "ct val records: $(nrec "$CT/records_val")"
( [ "$(nrec "$CT/records_train")" -ge 24000 ] || { say "ct train records: rebuild (~2-3 h)"; W=$TRAIN_WORKERS rebuild "$MT" "$CT/records_train" rebuild_ct_train; }
  say "ct train records: $(nrec "$CT/records_train")" ) &
P_CTTRAIN=$!
( for s in test train; do
    man=$MI_TEST; [ $s = train ] && man=$MI_TRAIN
    n_need=$(($(wc -l < "$man") - 1))
    [ "$(nrec "$IH/records_$s")" -ge $((n_need - 60)) ] || { say "in-house $s records: rebuild"; W=64 rebuild "$man" "$IH/records_$s" "rebuild_ih_$s"; }
    say "in-house $s records: $(nrec "$IH/records_$s")"
  done ) &
P_IH=$!
if [ "$(nrec "$CT/records_val_fixed")" -lt 1564 ]; then
  say "ct val fixed thresholds"; "$PY" "$VD_OLD/build_fixed_records.py" "$CT/records_val" "$CT/records_val_fixed" > "$LOG/fixed_val.log" 2>&1
fi
if [ ! -s "$REP/ctrate/sym_raw_ofix.csv" ]; then
  say "ct raw arm (template, build_fixed_raw renderer)"
  "$PY" "$HERE/build_raw_loc.py" --no-lobes --records "$CT/records_val" --out "$REP/ctrate/sym_raw_ofix" > "$LOG/raw.log" 2>&1
  export_arm ctrate sym_raw_ofix "$REP/ctrate/sym_raw_ofix" writer=template worksheets="$CT/records_val"
fi

# ---------------------------------------------------------------- GPU gate
gpu_free() { local u; u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$1" 2>/dev/null | head -1); [ -n "$u" ] && [ "$u" -lt 3000 ]; }
wait_gpu() {  # wait for the in-house-baseline chain + its scoring, then for the GPU itself
  while pgrep -f "run_inhouse_baselines.sh --foreground" > /dev/null || pgrep -f "inhouse_ctfb_after_chain.sh --foreground" > /dev/null; do sleep 120; done
  until gpu_free "$1"; do sleep 60; done
}

# ---------------------------------------------------------------- GPU jobs
lora_job() {   # gpu tag train dev
  local g=$1 tag=$2 tr=$3 dv=$4 ad="$CK/$2" out="$REP/ctrate/sym_$2"
  [ -s "$REP/ctrate/sym_$tag.csv" ] && { say "[$tag] done already"; return 0; }
  wait_gpu "$g"
  if [ ! -f "$ad/adapter_config.json" ]; then
    say "[$tag] train on GPU $g ($(wc -l < "$tr") pairs)"
    ( cd "$RW" && CUDA_VISIBLE_DEVICES=$g "$PY" train/train_lora.py --model "$MODEL" --train "$tr" --dev "$dv" --out "$ad" \
        --bs 4 --grad-accum 4 --max-len 3072 ) > "$LOG/train_$tag.log" 2>&1 || { say "!! [$tag] train failed"; return 1; }
  fi
  say "[$tag] generate on GPU $g"
  ( cd "$RW" && CUDA_VISIBLE_DEVICES=$g "$PY" eval_lora_gate.py --base "$MODEL" --adapter "$ad" --records "$CT/records_val_fixed" \
      --all-records --batch-size "$GENBATCH" --skip-existing --out "$out" ) > "$LOG/gen_$tag.log" 2>&1 || { say "!! [$tag] gen failed"; return 1; }
  export_arm ctrate "sym_$tag" "$out" writer="LoRA Qwen3.5-2B-Base ($(wc -l < "$tr") pairs)" worksheets="$CT/records_val_fixed" adapter="$ad"
  say "[$tag] done"
}
prompt_job() {  # gpu
  local g=$1 out="$REP/ctrate/sym_prompt_2b_ofix" port=8021
  [ -s "$REP/ctrate/sym_prompt_2b_ofix.csv" ] && return 0
  wait_gpu "$g"
  say "[prompt] serve Qwen3.5-2B on GPU $g :$port"
  MODEL="Qwen/Qwen3.5-2B" SERVED=qwen2b_ofix GPU="$g" PORT=$port setsid nohup bash "$RG/scripts/serve_qwen.sh" > "$LOG/serve_prompt.log" 2>&1 &
  local sp=$!
  for i in $(seq 1 90); do curl -sf localhost:$port/v1/models > /dev/null 2>&1 && break; sleep 10; done
  ( cd "$RW" && "$PY" writer.py --backend vllm --base-url http://localhost:$port/v1 --model qwen2b_ofix --mode informed \
      --records "$CT/records_val_fixed" --out "$out" --exemplars 3 --workers 32 --skip-existing ) > "$LOG/gen_prompt.log" 2>&1 \
    || say "!! [prompt] gen failed"
  kill -- -"$sp" 2>/dev/null; kill "$sp" 2>/dev/null; pkill -f "served-model-name qwen2b_ofix"
  export_arm ctrate sym_prompt_2b_ofix "$out" writer="prompt Qwen3.5-2B (informed, 3 exemplars)" worksheets="$CT/records_val_fixed"
  say "[prompt] done"
}
sft_prep() {   # build sft_clf / sft_clf_scoped (+ the original 736 subsets and sweep order) from the fixed train records
  [ -s "$CT/sft_clf/train.jsonl" ] && return 0
  say "sft: build pairs from fixed train records"
  "$PY" - "$VD_OLD/prep_lora_clf_sft.py" "$CT/prep_sft.py" "$CT/records_train" "$CT" <<'PYEOF' || return 1
import sys
src, dst, recs, out = sys.argv[1:5]
s = open(src).read()
a = 'paths = sorted(glob.glob(f"{RW}/records_train_grounded/*.json"))'
b = 'VD = "/workspace/code/text_route/vista_worksheets/value_dump"'
assert s.count(a) == 1 and s.count(b) == 1, "prep_lora_clf_sft.py changed; update run_symbolic_ofix.sh"
open(dst, "w").write(s.replace(a, f'paths = sorted(glob.glob("{recs}/*.json"))').replace(b, f'VD = "{out}"'))
PYEOF
  ( cd "$RW" && "$PY" "$CT/prep_sft.py" ) > "$LOG/sft.log" 2>&1 || { say "!! sft prep failed"; return 1; }
  "$PY" - "$VD_OLD" "$CT" <<'PYEOF' >> "$LOG/sft.log" 2>&1 || return 1
# same stems as the original runs: 736-pair subsets and the seeded sweep order (nested subsets)
import json, sys, os
old, new = sys.argv[1:3]
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
for kind in ("clf", "clf_scoped"):
    for split in ("train", "dev"):
        full = {r["stem"]: r for r in load(f"{new}/sft_{kind}/{split}.jsonl")}
        keep = [r["stem"] for r in load(f"{old}/sft_{kind}_small/{split}.jsonl") if "stem" in r]
        os.makedirs(f"{new}/sft_{kind}_small", exist_ok=True)
        with open(f"{new}/sft_{kind}_small/{split}.jsonl", "w") as f:
            n = 0
            for st in keep:
                if st in full: f.write(json.dumps(full[st]) + "\n"); n += 1
        print(f"sft_{kind}_small/{split}: {n}/{len(keep)} stems")
full = {r["stem"]: r for r in load(f"{new}/sft_clf/train.jsonl")}
order = [r["stem"] for r in load(f"{old}/sweep_shuffled.jsonl") if "stem" in r]
rest = [s for s in full if s not in set(order)]
with open(f"{new}/sweep_shuffled.jsonl", "w") as f:
    for st in [s for s in order if s in full] + rest: f.write(json.dumps(full[st]) + "\n")
print(f"sweep order: {sum(1 for s in order if s in full)} from the original shuffle + {len(rest)} new")
PYEOF
  for n in 2884 6000 12000 22914; do mkdir -p "$CT/sweep_n$n"; head -n $n "$CT/sweep_shuffled.jsonl" > "$CT/sweep_n$n/train.jsonl"; cp -f "$CT/sft_clf/dev.jsonl" "$CT/sweep_n$n/dev.jsonl"; done
  say "sft: $(wc -l < "$CT/sft_clf/train.jsonl") pairs; $(cat "$LOG/sft.log" | grep -E 'small|sweep' | tr '\n' ';')"
}

( prompt_job 3 ) &
P_PROMPT=$!
wait "$P_CTTRAIN"
if [ "$(nrec "$CT/records_train")" -lt 24000 ]; then say "!! ct train records incomplete ($(nrec "$CT/records_train")) -> LoRA stage skipped"
elif sft_prep; then
  ( lora_job 0 lora2b_clf_n22914_ofix "$CT/sweep_n22914/train.jsonl" "$CT/sweep_n22914/dev.jsonl" ) &
  ( lora_job 1 lora2b_clf_n12000_ofix "$CT/sweep_n12000/train.jsonl" "$CT/sweep_n12000/dev.jsonl"
    lora_job 1 lora2b_clf_ofix "$CT/sft_clf_small/train.jsonl" "$CT/sft_clf_small/dev.jsonl"
    lora_job 1 lora2b_clf_scoped_ofix "$CT/sft_clf_scoped_small/train.jsonl" "$CT/sft_clf_scoped_small/dev.jsonl" ) &
  ( lora_job 2 lora2b_clf_n6000_ofix "$CT/sweep_n6000/train.jsonl" "$CT/sweep_n6000/dev.jsonl"
    lora_job 2 lora2b_clf_n2884_ofix "$CT/sweep_n2884/train.jsonl" "$CT/sweep_n2884/dev.jsonl" ) &
fi
wait "$P_IH"; wait "$P_PROMPT"
if [ -f "$HERE/stage2_symbolic_ofix.sh" ]; then
  say "=== stage 2 (in-house arms + scoring) on GPU 3 while lanes 0-2 finish"
  ( bash "$HERE/stage2_symbolic_ofix.sh" --inline >> "$LOG/stage2.log" 2>&1 ) &
fi
wait
say "=== symbolic_ofix stage 1 done"
