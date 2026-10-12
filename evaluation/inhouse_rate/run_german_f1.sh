#!/usr/bin/env bash
# =============================================================================
# German label-F1 for the RRG arms via RATE + a multilingual LLM judge.
#
# WHY a multilingual LLM judge: RadBERT (the usual CT-RATE labeler) is
# English-only, so it can't read the German fine-tuned reports. RATE poses the
# same 87 Yes/No findings questions to a strong multilingual judge over BOTH the
# English no-FT and German FT reports, versus the SAME 87-column parquet GT
# → one categorization (macro/micro-F1) column comparable across every arm.
#
# JUDGE = Qwen3-30B-A3B-FP8 (served with sglang, which RATE's Batch API needs).
#   RATE's sglang is pinned to 0.4.7, which supports Qwen3MoE (this model) but has
#   NO qwen3_5 class → the newer Qwen3.5/3.6 (2B/9B/27B) can't be served here
#   without upgrading sglang and risking the Batch-API integration. The 30B-A3B is
#   also the exact judge behind the existing ct_chat/merlin reference numbers.
#
# This is ONE fire-and-forget unit: serve judge on GPU3 → RATE each ready arm →
# score vs GT → build table → shut the judge down. Re-runnable: arms whose
# questions.csv already exists are SKIPPED, so relaunch it as FT arms finish.
# (To redo a partial arm, delete its results/experiment_inhouse/rate_<arm>/ dir.)
#
#   nohup bash evaluation/inhouse_rate/run_german_f1.sh > evaluation/inhouse_rate/run.log 2>&1 &
#   GPU=3 PORT=8000 bash evaluation/inhouse_rate/run_german_f1.sh          # defaults
#   ARMS="symbolic_prompt global_noft" bash .../run_german_f1.sh   # subset
# =============================================================================
set -uo pipefail

# ---- paths -------------------------------------------------------------------
REPO=/workspace/code
RATE_REPO=/workspace/third_party/rate
EVAL=/workspace/code/runs/legacy_eval
EXP=$EVAL/results/experiment_inhouse                       # holds gt_labels.csv + yaml + sidecar
RATE_PY=$RATE_REPO/.venv/bin/python
EVAL_PY=$EVAL/.venv/bin/python
ARMDIR=$REPO/evaluation/inhouse_rate/arms
OUTDIR=$REPO/evaluation/inhouse_rate/rate_out                  # per-arm RATE working dirs
RESULTS=$REPO/evaluation/inhouse_rate/results
WORKDIR=$REPO/evaluation/inhouse_rate/rate_work                # cwd for RATE (temp_batch_*.jsonl land here, not in the RATE repo)
# Local copy of RATE's src with a 1-line patch: the batch body sets
# chat_template_kwargs.enable_thinking=False → Qwen3 skips the <think> chain, so each
# Yes/No is ~1 token not ~250 (the 3h questions stage → minutes). Same answers
# (--reasoning-parser already discarded <think>), matches the intended enable_thinking=False
# serve. No edits to the shared RATE repo. Flip back: model.enable_thinking:true in the config.
RATE_SRC=$REPO/evaluation/inhouse_rate/rate_src
RATE_CFG=${RATE_CFG:-$RATE_REPO/config/default_config.yaml}
YAML=$EXP/inhouse_chest_ct.yaml
SIDECAR=$EXP/inhouse_chest_ct_question_to_label.json
mkdir -p "$OUTDIR" "$RESULTS" "$WORKDIR"

GPU=${GPU:-3}
GPUS=${GPUS:-$GPU}          # comma-list for data-parallel, e.g. "0,1,2,3" (uses all 4 GPUs)
DP=${DP:-1}                 # sglang --dp-size = #judge replicas (set = number of GPUS)
PORT=${PORT:-8000}
MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-FP8}
MEM_FRAC=${MEM_FRAC:-0.85}
# priority order: no-FT conditioning comparison first, then FT, hybrid last.
ARMS=${ARMS:-"symbolic_prompt symbolic_ctrate_noft global_noft lesion_noft anat_noft symbolic_lora global_ft lesion_ft anat_ft hybrid_noft symbolic_raw"}

# ---- caches → /workspace (root has only ~8-14GB; sglang/flashinfer/triton/outlines
#      would otherwise fill it and the server dies "No space left on device") ----
CACHE=/workspace/.cache
export HF_HOME=/workspace/data/hf_cache
export XDG_CACHE_HOME="$CACHE"                         # outlines/flashinfer/misc ~/.cache
export TRITON_CACHE_DIR="$CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor"
export TORCH_HOME="$CACHE/torch"
export CUDA_CACHE_PATH="$CACHE/nv"
export OUTLINES_CACHE_DIR="$CACHE/outlines"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-/workspace/.cache}"
export TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions"
export TMPDIR=/dev/shm/rate_tmp
export SGLANG_STORAGE=$CACHE/sglang_storage            # batch input/output files
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$RATE_REPO/.venv/bin:$CUDA_HOME/bin:$PATH"
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
# All traffic is localhost (sglang) and the model is cached, so NO proxy is ever
# needed. Some shells (incl. the Claude sandbox) export ALL_PROXY=socks5h://... ;
# the OpenAI/httpx client then builds a SOCKS transport EAGERLY at construction and
# dies "socksio not installed" BEFORE any request — NO_PROXY can't save it. Unset all.
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY FTP_PROXY GRPC_PROXY RSYNC_PROXY \
      http_proxy https_proxy all_proxy ftp_proxy grpc_proxy rsync_proxy 2>/dev/null || true
export CUDA_VISIBLE_DEVICES=$GPUS
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_HOME" "$CUDA_CACHE_PATH" \
         "$OUTLINES_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer" \
         "$TORCH_EXTENSIONS_DIR" "$TMPDIR" "$SGLANG_STORAGE" 2>/dev/null

# preflight: caches must NOT be on the root device
root_dev=$(df -P / | awk 'NR==2{print $1}')
for p in "$HF_HOME" "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE/.cache/flashinfer" "$TMPDIR" "$SGLANG_STORAGE"; do
  d=$(df -P "$p" 2>/dev/null | awk 'NR==2{print $1}')
  [[ "$d" == "$root_dev" ]] && { echo "[X] cache $p is on ROOT ($root_dev) — refusing (would fill root)"; exit 1; }
done
[[ -d "$HF_HOME/hub/models--${MODEL//\//--}" ]] || { echo "[X] $MODEL not cached under $HF_HOME/hub"; exit 1; }
for f in "$YAML" "$SIDECAR" "$EXP/gt_labels.csv"; do [[ -f "$f" ]] || { echo "[X] missing $f"; exit 1; }; done

echo "=== German label-F1 | judge=$MODEL | GPUS=$GPUS dp=$DP port=$PORT | $(date '+%F %T') ==="

# ---- judge lifecycle — RESILIENT to mid-run death (host OOM killed it once) --
# The judge is a 30GB process; under host-RAM pressure (concurrent gen/other GPUs) the
# OOM-killer can take it mid-run. Serving once and never re-checking (the old bug) let
# every subsequent arm fail on "Connection error". Now: check before each arm, restart
# if dead, and require a COMPLETE questions.csv before trusting/skipping an arm.
SGLOG=$RESULTS/sglang_serve.log
SERVER_PID=""
judge_up() { curl -s -m 4 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q "$MODEL"; }
uniq_studies() { tail -n +2 "$1" 2>/dev/null | cut -d, -f1 | sort -u | grep -c .; }
vram_wait() {
  local need_mib i free
  need_mib=$(awk "BEGIN{printf \"%d\", 94000*${MEM_FRAC}}")
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  for i in $(seq 1 30); do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPUS%%,*}" 2>/dev/null | head -1 | tr -dc '0-9')
    [[ -z "$free" ]] && return 0
    [[ "$free" -ge "$need_mib" ]] && { echo "  [vram] GPU$GPU free=${free}MiB ok"; return 0; }
    echo "  [vram] GPU$GPU free=${free}MiB < ${need_mib} — wait ($i/30)"; sleep 10
  done
}
serve_judge() {
  local i
  vram_wait
  echo "--- launching sglang judge → $SGLOG"
  "$RATE_PY" -m sglang.launch_server --model-path "$MODEL" --served-model-name "$MODEL" \
      --reasoning-parser qwen3 --host 127.0.0.1 --port "$PORT" --dp-size "$DP" \
      --mem-fraction-static "$MEM_FRAC" --schedule-conservativeness 0.1 \
      --file-storage-path "$SGLANG_STORAGE" >> "$SGLOG" 2>&1 &
  SERVER_PID=$!
  echo -n "--- waiting for judge readiness "
  for i in $(seq 1 120); do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo; echo "[X] sglang died at launch — see $SGLOG"; tail -20 "$SGLOG"; return 1; }
    judge_up && { echo " ready (~$((i*10))s)"; return 0; }
    echo -n "."; sleep 10
  done
  echo " [X] not ready after 20min"; return 1
}
ensure_judge() {   # (re)start the judge if it stopped answering
  judge_up && return 0
  echo "--- judge DOWN — (re)starting (likely host-OOM mid-run)"
  kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null
  serve_judge
}
cleanup() { echo "--- shutting judge down (pid $SERVER_PID)"; kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }
trap cleanup EXIT
serve_judge || { echo "[X] initial judge launch failed"; exit 1; }

# ---- wire $PORT into the RATE client -----------------------------------------
# The RATE config hardcodes server.port (8000); the judge is served on $PORT. Without
# this patch, PORT!=8000 serves the judge fine (health check uses $PORT) but RATE uploads
# batches to :8000 -> "Failed to upload batch file: Connection error" -> empty questions.csv.
RATE_CFG_RUN="$WORKDIR/rate_config_port${PORT}.yaml"
sed "s/^\([[:space:]]*port:[[:space:]]*\).*/\1$PORT/" "$RATE_CFG" > "$RATE_CFG_RUN"
grep -q "port: $PORT" "$RATE_CFG_RUN" || { echo "[X] failed to patch RATE config port -> $PORT"; exit 1; }
echo "--- RATE client config: $RATE_CFG_RUN (port $PORT)"

# ---- RATE each ready arm, then score vs GT (resilient) ----------------------
for arm in $ARMS; do
  csv=$ARMDIR/$arm.csv
  [[ -f "$csv" ]] || { echo "  [skip] $arm — no CSV (not generated yet)"; continue; }
  # real record count via a CSV parser — NOT wc -l: German reports contain embedded
  # newlines, so wc -l overcounts ~10x and would make the completeness check never pass.
  exp=$(python3 -c "import csv,sys;print(max(0,sum(1 for _ in csv.reader(open(sys.argv[1])))-1))" "$csv" 2>/dev/null || echo 0)
  q=$OUTDIR/rate_$arm/questions.csv
  # skip ONLY if a COMPLETE questions.csv exists (>=90% of expected studies); a partial/
  # stale file (the global_noft n=201 bug) is regenerated, never scored as-is.
  if [[ -f "$q" ]]; then
    have=$(uniq_studies "$q")
    if (( have * 10 >= exp * 9 )); then
      echo "  [skip RATE] $arm — complete ($have/$exp studies), scoring"
      "$EVAL_PY" "$REPO/evaluation/inhouse_rate/score_arm_f1.py" "$arm" "$q" --bootstrap 500; continue
    fi
    echo "  [redo] $arm — partial questions.csv ($have/$exp) — regenerating"
  fi
  rm -rf "$OUTDIR/rate_$arm"        # always start RATE from a clean dir (drop stale partials)
  ok=0
  for attempt in 1 2; do
    ensure_judge || { echo "  [X] judge unavailable — aborting $arm"; break; }
    echo "  [RATE] $arm ($exp reports, attempt $attempt) → $OUTDIR/rate_$arm"
    ( cd "$WORKDIR" && "$RATE_PY" "$RATE_SRC/cli.py" --config "$RATE_CFG_RUN" \
        --input-files "$csv" --modality-config "$YAML" --save-dir "$OUTDIR/rate_$arm" \
        --accession-col accnr --report-col generated_report ) > "$RESULTS/rate_$arm.log" 2>&1
    have=$(uniq_studies "$q")
    if [[ -f "$q" ]] && (( have * 10 >= exp * 9 )); then ok=1; break; fi
    echo "  [!] $arm incomplete ($have/$exp) — judge likely died mid-arm; retrying"; rm -rf "$OUTDIR/rate_$arm"
  done
  if (( ok )); then
    "$EVAL_PY" "$REPO/evaluation/inhouse_rate/score_arm_f1.py" "$arm" "$q" --bootstrap 500
  else
    echo "  [X] $arm failed after retries — see $RESULTS/rate_$arm.log"; tail -8 "$RESULTS/rate_$arm.log"
  fi
done

# ---- 3) combined table ------------------------------------------------------
echo "--- combined F1 table:"
"$EVAL_PY" "$REPO/evaluation/inhouse_rate/results_table.py"
echo "=== done | $(date '+%F %T') ==="
