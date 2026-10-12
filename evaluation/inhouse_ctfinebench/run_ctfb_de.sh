#!/usr/bin/env bash
# =============================================================================
# CT-FineBench (replicated) on the German cohort — fire-and-forget.
#
# Serves its OWN Qwen3-30B-A3B judge on GPU $GPU:$PORT (default GPU 0, port 8001)
# so it runs IN PARALLEL with the RATE F1 job (which owns GPU3:8000). Then:
#   1) build German gold ONCE (judge extracts attribute answers from the befund),
#   2) score each arm's reports vs that gold (Phi_QA + Phi_Compare, 0/0.5/1),
#   3) write a micro/macro CTFB table.
# Judge is no-think (ctfinebench_eval.Judge sets enable_thinking=False) → fast.
#
# CTFB is EXPENSIVE (fine-grained QA). LIMIT caps studies for a first pass; raise to
# 2953 for the full cohort once the anchor looks right.
#   nohup bash evaluation/inhouse_ctfinebench/run_ctfb_de.sh > evaluation/inhouse_ctfinebench/run.log 2>&1 &
#   GPU=0 PORT=8001 LIMIT=500 bash evaluation/inhouse_ctfinebench/run_ctfb_de.sh
# Idempotent: gold + per-arm metrics are skipped if already present.
# =============================================================================
set -uo pipefail

REPO=/workspace/code
RATE_REPO=/workspace/third_party/rate
EVAL_PY=python   # has requests/pandas
HERE=$REPO/evaluation/inhouse_ctfinebench
ARMDIR=$REPO/evaluation/inhouse_rate/arms
GOLD=$HERE/gold/inhouse_qa_test.json
MET=$HERE/metrics
mkdir -p "$HERE/gold" "$MET" "$HERE/logs"

GPU=${GPU:-0}
GPUS=${GPUS:-$GPU}          # comma-list for data-parallel when serving our own judge
DP=${DP:-1}                 # sglang --dp-size (= #GPUS) if we serve our own judge
PORT=${PORT:-8001}          # set PORT=8000 to SHARE F1's judge instead of serving our own
MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-FP8}
MEM_FRAC=${MEM_FRAC:-0.85}
LIMIT=${LIMIT:-500}          # studies; set to 2953 for the full cohort
WORKERS=${WORKERS:-64}
ARMS=${ARMS:-"symbolic_prompt global_noft lesion_noft anat_noft symbolic_lora global_ft lesion_ft anat_ft hybrid_noft symbolic_raw symbolic_ctrate_noft"}

# ---- caches -> /workspace + no proxy (same hygiene as the RATE runner) ----
CACHE=/workspace/.cache
export HF_HOME=/workspace/data/hf_cache XDG_CACHE_HOME="$CACHE" TRITON_CACHE_DIR="$CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" TORCH_HOME="$CACHE/torch" CUDA_CACHE_PATH="$CACHE/nv"
export OUTLINES_CACHE_DIR="$CACHE/outlines" FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-/workspace/.cache}"
export TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions" TMPDIR=/dev/shm/ctfb_tmp
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$RATE_REPO/.venv/bin:$CUDA_HOME/bin:$PATH"
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy 2>/dev/null || true
export CUDA_VISIBLE_DEVICES=$GPUS
mkdir -p "$TRITON_CACHE_DIR" "$TORCH_HOME" "$CUDA_CACHE_PATH" "$OUTLINES_CACHE_DIR" \
         "$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer" "$TMPDIR" 2>/dev/null

BASE_URL="http://127.0.0.1:$PORT/v1"
echo "=== CTFB-DE | judge=$MODEL | GPU=$GPU port=$PORT | LIMIT=$LIMIT | $(date '+%F %T') ==="

# ---- judge: REUSE one already up on $PORT (e.g. F1's dp-4 judge → run concurrently,
#      share all GPUs) or serve our own ----
SGLOG=$HERE/logs/sglang_serve.log
SERVER_PID=""
if curl -s -m 4 "$BASE_URL/models" 2>/dev/null | grep -q "$MODEL"; then
  echo "--- reusing judge already up on :$PORT (shared — CTFB runs concurrently on it)"
else
  need=$(awk "BEGIN{printf \"%d\", 94000*${MEM_FRAC}}")
  if command -v nvidia-smi >/dev/null 2>&1; then
    for i in $(seq 1 30); do
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPUS%%,*}" 2>/dev/null | head -1 | tr -dc '0-9')
      [[ -z "$free" || "$free" -ge "$need" ]] && break
      echo "  [vram] GPU${GPUS%%,*} free=${free}MiB < ${need} — waiting ($i/30)"; sleep 10
    done
  fi
  echo "--- launching sglang judge (GPUS=$GPUS dp=$DP) → $SGLOG"
  CUDA_VISIBLE_DEVICES=$GPUS "$RATE_REPO/.venv/bin/python" -m sglang.launch_server \
      --model-path "$MODEL" --served-model-name "$MODEL" \
      --reasoning-parser qwen3 --host 127.0.0.1 --port "$PORT" --dp-size "$DP" \
      --mem-fraction-static "$MEM_FRAC" --schedule-conservativeness 0.1 > "$SGLOG" 2>&1 &
  SERVER_PID=$!
  trap 'echo "--- shutting judge down"; kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null' EXIT
  echo -n "--- waiting for judge "
  for i in $(seq 1 120); do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo; echo "[X] judge died — see $SGLOG"; tail -20 "$SGLOG"; exit 1; }
    curl -s -m 3 "$BASE_URL/models" 2>/dev/null | grep -q "$MODEL" && { echo " ready ($((i*10))s)"; break; }
    echo -n "."; sleep 10; [[ $i -eq 120 ]] && { echo "[X] not ready"; exit 1; }
  done
fi

# ---- 1) build German gold once ----
if [[ -f "$GOLD" ]]; then
  echo "--- gold exists ($(python3 -c "import json;print(len(json.load(open('$GOLD'))))" 2>/dev/null) studies) — skip"
else
  echo "--- building German CTFB gold (LIMIT=$LIMIT)"
  "$EVAL_PY" "$HERE/ctfb_de.py" gold --base-url "$BASE_URL" --model "$MODEL" \
      --limit "$LIMIT" --workers "$WORKERS" --out "$GOLD" || { echo "[X] gold build failed"; exit 1; }
fi

# ---- 2) score each arm ----
for arm in $ARMS; do
  csv=$ARMDIR/$arm.csv
  [[ -f "$csv" ]] || { echo "  [skip] $arm — no CSV"; continue; }
  out=$MET/$arm.json
  [[ -f "$out" ]] && { echo "  [skip score] $arm — metrics exist"; continue; }
  "$EVAL_PY" "$HERE/ctfb_de.py" score --base-url "$BASE_URL" --model "$MODEL" \
      --gold "$GOLD" --reports "$csv" --arm "$arm" --limit "$LIMIT" --workers "$WORKERS" \
      --out "$out" > "$HERE/logs/score_$arm.log" 2>&1 \
      || { echo "  [X] $arm failed — see logs/score_$arm.log"; tail -8 "$HERE/logs/score_$arm.log"; continue; }
  python3 -c "import json;d=json.load(open('$out'));print(f\"  {d['arm']:18s} CTFB micro {d['ctfb_micro']:.1f} / macro {d['ctfb_macro']:.1f}  (n_qa {d['n_qa']})\")"
done

echo "--- CTFB table:"; python3 -c "
import json,glob,os
rows=[json.load(open(p)) for p in sorted(glob.glob('$MET/*.json'))]
print(f\"{'arm':20s} {'CTFB-micro':>10s} {'CTFB-macro':>10s} {'n_qa':>7s}\")
for d in rows: print(f\"{d['arm']:20s} {d['ctfb_micro']:>10.1f} {d['ctfb_macro']:>10.1f} {d['n_qa']:>7d}\")
" 2>/dev/null
echo "=== done | $(date '+%F %T') ==="
