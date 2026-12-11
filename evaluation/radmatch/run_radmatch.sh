#!/usr/bin/env bash
# RadMatch 0.3.9 (Corbiere et al., arXiv 2609.01470; github.com/raidium-med/RadMatch @ f093bbf, Apache-2.0) as the
# error-counting judge on CT-RATE: every Table 1 system, its own chance level (each report against another study's
# reference) and the wrong-patient control (57,868 pairs, runs/external_baselines/green/inputs_ctrate.jsonl).
# The judge is LOCAL: Gemma-4-31B-it (the paper's judge) behind one vLLM server per GPU, on 127.0.0.1 only.
# Fire and forget on the GPU host; detaches.
#   bash evaluation/radmatch/run_radmatch.sh            start (GPUS=2,3; SCOPE=all)
#   bash evaluation/radmatch/run_radmatch.sh status
#   bash evaluation/radmatch/run_radmatch.sh stop
# Steps: deps check, with a CPU check that the vLLM env can serve the judge (check_judge_env.py) -> one judge server per
# GPU -> smoke test (8 pairs, all must be judged) -> timing (64 pairs, prints an estimate for the rest) -> full run: all
# "obs" and "control" pairs (29,716), then the "null" pairs -> RadMatch's own summaries -> "done". Resumable: a restart
# skips the pairs already judged, with any number of GPUs.
# Scoring (CPU) afterwards: python3 evaluation/radmatch/score_radmatch.py
#
# Settings (environment):
#   GPUS=2,3            one judge server per GPU (our jobs keep to GPUs 2 and 3, shared with other jobs of ours); a
#                       server's memory share is taken from the memory free on its card when it starts:
#                       (free - 4 GB) / total, at most MAX_UTIL (0.85 for fp8); it needs MIN_FREE_GB free (56 for fp8)
#   SCOPE=all           all | obs+control (stop before the null pairs; `--scope obs+control` scores that part at any time)
#   PRECISION=fp8       fp8 = the paper's serving (vLLM --quantization fp8 --kv-cache-dtype fp8, README of RadMatch);
#                       bf16 = unquantized weights (62 GB per card). One output folder holds one precision.
#   WORKERS=32          pairs in flight per GPU (the paper times 32 workers on one server)
#   KV_DTYPE            KV-cache type (fp8 with PRECISION=fp8, as in RadMatch's README; auto = the weights' type)
#   OUT, INPUTS, MODEL, VPY, PORT0=18300, MIN_FREE_GB, MAX_UTIL, SMOKE_N=8, TIMING_N=64, RETRY_DEGRADED=0,
#   SKIP_JUDGE_CHECK=1 (start the servers without the CPU check of the vLLM env)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R="$(cd "$HERE/../.." && pwd)"
export OUT="${OUT:-$R/runs/evaluation/radmatch}"
export INPUTS="${INPUTS:-$R/runs/external_baselines/green/inputs_ctrate.jsonl}"
export GPUS="${GPUS:-2,3}" SCOPE="${SCOPE:-all}" PRECISION="${PRECISION:-fp8}" WORKERS="${WORKERS:-32}"
export PORT0="${PORT0:-18300}" SMOKE_N="${SMOKE_N:-8}" TIMING_N="${TIMING_N:-64}" RETRY_DEGRADED="${RETRY_DEGRADED:-0}"
# vLLM 0.19.1 + transformers 5.5.4, our own env (requirements_vllm.lock.txt). The shared /workspace/.venvs/vllm has
# transformers 5.17, whose per-layer Gemma 4 config vLLM 0.19.1 cannot read (the judge did not start, 2026-12-02).
VENVDIR="$R/_work/envs/radmatch_vllm"
export VPY="${VPY:-$VENVDIR/bin/python}"
export MODEL="${MODEL:-/workspace/checkpoints/fora/weights/gemma-4-31B-it}"    # google/gemma-4-31B-it @ 3548789, unmodified
SERVED=google/gemma-4-31B-it                                                 # the name RadMatch's examples use
ENVDIR="$R/_work/envs/radmatch"; PY="$ENVDIR/bin/python"                     # RadMatch 0.3.9 + its locked deps (CPU only)
CACHE="$R/_work/cache/vllm_radmatch"
LOG="$OUT/logs"; PIDF="$OUT/run.pid"; STEP="$OUT/step"; KEYF="$OUT/.judge_key"; SRV="$OUT/servers.txt"
DRIVER="$HERE/radmatch_ctrate.py"
# sha256 of the files that fix the judge's prompt rendering and weights index (the two weight shards, 49,784,788,364 and
# 12,761,549,884 bytes, were sha256-checked against google/gemma-4-31B-it on 2026-12-02; here only their size)
MODEL_SHA="e967dd38bc5cfd38bd09a995a7bf4a754075df2b46aba68f7fbb5a791e6d8dd1  config.json
cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f  tokenizer.json
36e3a42e5cf14cd0020e72d92e1fdd9970f59b82170e421f0cbe1bb42bead3f0  chat_template.jinja
d4aff3b976d69c123a29d1c085d7ba4de1ac3f4ca1726a7f81e1b11462a64ea2  model.safetensors.index.json"

say() { echo "$(date '+%F %T') $*"; }
step() { echo "$*" > "$STEP"; say "== step: $*"; }
case "$PRECISION" in
  fp8)  KV=${KV_DTYPE:-fp8}; QUANT=(--quantization fp8 --kv-cache-dtype "$KV"); MAXUTIL=${MAX_UTIL:-0.85}; MINFREE=${MIN_FREE_GB:-56} ;;
  bf16) KV=${KV_DTYPE:-auto}; QUANT=(--dtype bfloat16 --kv-cache-dtype "$KV"); MAXUTIL=${MAX_UTIL:-0.92}; MINFREE=${MIN_FREE_GB:-82} ;;
  *) echo "PRECISION must be fp8 or bf16" >&2; exit 2 ;;
esac
case "$SCOPE" in all|obs+control) ;; *) echo "SCOPE must be all or obs+control" >&2; exit 2 ;; esac
# vLLM's memory share for one GPU from what is free now (other jobs may hold memory): (free - 4 GB) / total, at most
# MAXUTIL; empty output if less than MINFREE GB is free (fp8: weights about 35 GB + KV cache; bf16: 62 GB + KV cache)
util_for() {
  nvidia-smi --query-gpu=memory.free,memory.total --format=csv,noheader,nounits -i "$1" \
    | awk -F', ' -v max="$MAXUTIL" -v min="$MINFREE" '{ u = ($1 - 4096) / $2; if (u > max) u = max;
        if ($1 < min * 1024) print ""; else printf "%.2f", u }'
}
alive() { kill -0 -- "-$1" 2>/dev/null; }   # any process left in that process group
servers_alive() { local g p pg; [ -f "$SRV" ] && while read -r g p pg; do alive "$pg" && return 0; done < "$SRV"; return 1; }
health() { curl -sf --noproxy '*' -m 5 "http://127.0.0.1:$1/health" > /dev/null 2>&1; }

build_env() {  # needs pypi.org; RadMatch and every dependency pinned by hash (RadMatch's own uv.lock)
  export UV_CACHE_DIR="$R/_work/uv-cache" UV_LINK_MODE=copy
  local uv="${UV:-$HOME/.local/bin/uv}"
  [ -x "$PY" ] || "$uv" venv --python 3.12 "$ENVDIR" || return 1
  "$uv" pip install --python "$PY" --require-hashes -r "$HERE/requirements.lock.txt"
}
build_vllm_env() {  # needs pypi.org (about 6 GB of wheels); every package pinned by hash
  export UV_CACHE_DIR="$R/_work/uv-cache" UV_PYTHON_INSTALL_DIR="$R/_work/uv-python" UV_LINK_MODE=copy
  local uv="${UV:-$HOME/.local/bin/uv}"
  [ -x "$VENVDIR/bin/python" ] || "$uv" venv --python 3.11 --python-preference only-managed "$VENVDIR" || return 1
  "$uv" pip install --python "$VENVDIR/bin/python" --require-hashes -r "$HERE/requirements_vllm.lock.txt"
}

# the serving line of RadMatch's README (one card instead of two: no --tensor-parallel-size), on 127.0.0.1 only;
# check_judge_env.py reads the same arguments with vLLM's own parser before a server is started
SERVER_ARGS=(--model "$MODEL" --served-model-name "$SERVED" --host 127.0.0.1 "${QUANT[@]}" --max-model-len 65536
  --limit-mm-per-prompt '{"image":0,"audio":0,"video":0}'
  --structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'
  --enable-prompt-tokens-details --disable-uvicorn-access-log)
judge_env() {  # gpu port: the environment of a judge server (and of the CPU check)
  export CUDA_VISIBLE_DEVICES="$1" CUDA_DEVICE_ORDER=PCI_BUS_ID
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/workspace/data/hf_cache TOKENIZERS_PARALLELISM=false
  export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1                      # no usage report to the vLLM project
  export XDG_CACHE_HOME="$CACHE" VLLM_CACHE_ROOT="$CACHE/vllm" TRITON_CACHE_DIR="$CACHE/triton"
  export TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" TORCH_HOME="$CACHE/torch" CUDA_CACHE_PATH="$CACHE/nv"
  export FLASHINFER_WORKSPACE_BASE="$CACHE/flashinfer" TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions"
  export MPLCONFIGDIR="$CACHE/mpl" TMPDIR="/dev/shm/radmatch_$(id -un)_$2"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
  export PATH="$(dirname "$VPY"):$CUDA_HOME/bin:$PATH"
  case "$VPY" in "$R"/_work/*) ;; *) export PYTHONDONTWRITEBYTECODE=1 ;; esac   # never write .pyc into a foreign env
  mkdir -p "$TMPDIR"
}
start_server() {  # gpu port memory-share
  (
    judge_env "$1" "$2"; export VLLM_API_KEY="$(cat "$KEYF")"
    # setsid: each server leads its own process group, so it can be stopped with its engine processes
    if [ -n "${SERVER_CMD:-}" ]; then exec setsid $SERVER_CMD "$2"; fi   # test hook: a stand-in server (selftest_stub.py)
    exec setsid "$VPY" -m vllm.entrypoints.openai.api_server "${SERVER_ARGS[@]}" --port "$2" --gpu-memory-utilization "$3"
  ) > "$LOG/server_gpu$1.log" 2>&1 &
}

stop_servers() {  # vLLM 0.19 can hang at exit (see green_vllm.py): TERM, wait up to 30 s, then KILL each server group
  local g p pg
  [ -f "$SRV" ] || return 0
  while read -r g p pg; do kill -TERM -- "-$pg" 2>/dev/null; done < "$SRV"
  for _ in $(seq 1 30); do servers_alive || break; sleep 1; done
  while read -r g p pg; do kill -KILL -- "-$pg" 2>/dev/null; done < "$SRV"
  rm -f "$SRV"
}
fail() { step "FAILED: $*"; stop_servers; rm -f "$PIDF"; exit 1; }

drv() {
  local extra=(); [ "$RETRY_DEGRADED" = 1 ] && extra+=(--retry-degraded)
  "$PY" -u "$DRIVER" --inputs "$INPUTS" --out "$OUT" --endpoints "$URLS" --api-key-file "$KEYF" \
    --model "$SERVED" --workers "$((WORKERS * NG))" --judge-tag "$TAG" "${extra[@]}" "$@"
}

main() {
  echo $$ > "$PIDF"
  trap stop_servers EXIT   # whatever ends the launcher, no judge server is left on a GPU
  step "deps"
  if ! "$PY" -c "import radmatch, sys; sys.exit(radmatch.__version__ != '0.3.9')" 2>/dev/null; then
    say "building $ENVDIR (RadMatch 0.3.9, hash-pinned)"
    build_env || fail "could not build $ENVDIR (needs pypi.org); see $LOG/main.log"
  fi
  plan=$("$PY" "$DRIVER" --inputs "$INPUTS" --out "$OUT" --plan) || fail "RadMatch env or inputs do not load (see $LOG/main.log)"
  echo "$plan"
  left=$(echo "$plan" | awk -v k="$([ "$SCOPE" = all ] && echo all || echo obs+control)" '$1 == "LEFT" { for (i = 2; i <= NF; i++) { split($i, a, "="); if (a[1] == k) print a[2] } }')
  if [ ! -x "$VPY" ] && [ "$VPY" = "$VENVDIR/bin/python" ]; then
    say "building $VENVDIR (vLLM 0.19.1 + transformers 5.5.4, hash-pinned)"
    build_vllm_env || fail "could not build $VENVDIR (needs pypi.org); see $LOG/main.log"
  fi
  if [ -z "${SERVER_CMD:-}" ]; then
    [ -x "$VPY" ] || fail "no vLLM python at $VPY"
    (cd "$MODEL" && echo "$MODEL_SHA" | sha256sum -c --quiet) || fail "judge files in $MODEL differ from google/gemma-4-31B-it @ 3548789"
    [ "$(stat -c %s "$MODEL/model-00001-of-00002.safetensors" 2>/dev/null)" = 49784788364 ] \
      && [ "$(stat -c %s "$MODEL/model-00002-of-00002.safetensors" 2>/dev/null)" = 12761549884 ] \
      || fail "judge weight shards in $MODEL are missing or have another size"
    VLLM_V=$("$VPY" -c "import importlib.metadata as m; print(m.version('vllm') + ' with transformers ' + m.version('transformers'))" 2>/dev/null) || fail "vLLM does not load in $VPY"
  else
    VLLM_V=stub
  fi
  # what serves the judge; stamped into run_config.json, and a restart with another value is refused
  TAG="gemma-4-31B-it@3548789 $PRECISION (KV cache $KV), vLLM $VLLM_V, xgrammar json_schema without free whitespace, max-model-len 65536, thinking off"
  IFS=, read -ra G <<< "$GPUS"; NG=${#G[@]}
  mkdir -p "$CACHE"/{vllm,triton,inductor,torch,nv,flashinfer,torch_extensions,mpl}
  [ -s "$KEYF" ] || (umask 077; head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$KEYF")

  if [ "${left:-1}" = 0 ]; then
    say "every pair of scope $SCOPE is judged already: no judge needed"
  else
  # CPU check, before any GPU is used: vLLM parses the server arguments, builds its config for the judge, renders the
  # chat template and compiles RadMatch's three schemas (a vLLM/transformers pair that cannot read the judge fails HERE)
  if [ "${SKIP_JUDGE_CHECK:-0}" = 1 ]; then say "CPU check of the vLLM env skipped (SKIP_JUDGE_CHECK=1)"; rc=0; else
  step "deps: can the vLLM env serve the judge (CPU check)"
  "$PY" "$DRIVER" --model "$SERVED" --dump-schemas "$OUT/judge_schemas.json" || fail "RadMatch's request schemas could not be written"
  ( judge_env "${G[0]}" "$PORT0"
    exec "$VPY" "$HERE/check_judge_env.py" --schemas "$OUT/judge_schemas.json" ${SERVER_CMD:+--pretend-gpu} -- \
      "${SERVER_ARGS[@]}" --port "$PORT0" --gpu-memory-utilization 0.85 ) > "$LOG/judge_env_check.log" 2>&1
  rc=$?; grep -A 6 -E "JUDGE ENV (OK|CHECK FAILED)" "$LOG/judge_env_check.log" | cut -c1-600
  fi
  [ "$rc" -eq 0 ] || { [ "$rc" -ne 1 ] && tail -n 6 "$LOG/judge_env_check.log"; fail "the vLLM env cannot serve the judge: $(grep -m 1 'CHECK FAILED' "$LOG/judge_env_check.log" | cut -c1-160) (see $LOG/judge_env_check.log)"; }
  step "judge servers on GPUs $GPUS ($PRECISION)"
  : > "$SRV"; ports=(); pids=()
  for i in "${!G[@]}"; do
    g=${G[$i]}; port=$((PORT0 + i))
    health "$port" && fail "port $port already answers; another run? (stop it, or set PORT0)"
    u=$(util_for "$g"); [ -n "$u" ] || fail "GPU $g has less than $MINFREE GB free; free it, set GPUS, or lower MIN_FREE_GB"
    start_server "$g" "$port" "$u"; pids+=($!); ports+=("$port")
    echo "$g $port $!" >> "$SRV"
    say "GPU $g: memory share $u -> judge on port $port (pid $!, log $LOG/server_gpu$g.log)"
    sleep "${STAGGER:-20}"   # stagger the weight loading
  done
  for t in $(seq 1 "${SERVER_WAIT:-360}"); do   # up to 1 h: 62 GB of weights per server
    pending=0
    for i in "${!G[@]}"; do
      kill -0 "${pids[$i]}" 2>/dev/null || { tail -n 15 "$LOG/server_gpu${G[$i]}.log"; fail "judge on GPU ${G[$i]} exited (see $LOG/server_gpu${G[$i]}.log)"; }
      health "${ports[$i]}" || pending=$((pending + 1))
    done
    [ "$pending" -eq 0 ] && break
    sleep 10
  done
  [ "$pending" -eq 0 ] || fail "judge servers not ready after the wait (see $LOG/server_gpu*.log)"
  URLS=$(printf 'http://127.0.0.1:%s/v1,' "${ports[@]}"); URLS=${URLS%,}
  grep -h -E "GPU KV cache size|Maximum concurrency" "$LOG"/server_gpu*.log 2>/dev/null | sed 's/^/  /'
  say "judges ready: $URLS"

  step "smoke ($SMOKE_N pairs)"
  drv --scope "$SCOPE" --phase smoke --limit "$SMOKE_N" > "$LOG/smoke.log" 2>&1; rc=$?
  line=$(grep -E "SMOKE (ok=|nothing)" "$LOG/smoke.log" | tail -n 1 | cut -d' ' -f3-); say "${line:-no smoke summary}"
  grep -q "CONFIG MISMATCH" "$LOG/smoke.log" && { grep -A 3 "CONFIG MISMATCH" "$LOG/smoke.log"; fail "$OUT holds results of another judge configuration (PRECISION, vLLM or RadMatch changed): use another OUT"; }
  fb=$(sed -n 's/.* fallback=\([0-9]*\) .*/\1/p' <<< "$line")
  if [ "$rc" -ne 0 ] || [ -z "$line" ] || { [[ "$line" != *"nothing to do"* ]] && { [[ "$line" != *" failed=0 "* ]] || [ "${fb:-0}" -gt 1 ]; }; }; then
    tail -n 5 "$LOG/smoke.log"; fail "smoke test: a pair was not judged, or more than one matching fell back (see $LOG/smoke.log)"
  fi

  step "timing ($TIMING_N pairs)"
  drv --scope "$SCOPE" --phase timing --limit "$TIMING_N" > "$LOG/timing.log" 2>&1 || { tail -n 5 "$LOG/timing.log"; fail "timing run (see $LOG/timing.log)"; }
  grep -E "TIMING|ESTIMATE|calls|per pair" "$LOG/timing.log" | sed 's/^[0-9-]* [0-9:]* /  /'
  est=$(grep -E "ESTIMATE" "$LOG/timing.log" | sed 's/.*ESTIMATE /estimate /; s/ for [0-9]* pairs = .*//' | tr '\n' ';')

  step "full run: obs + control pairs on GPUs $GPUS | $est"
  drv --scope obs+control --phase full >> "$LOG/full.log" 2>&1 || { tail -n 5 "$LOG/full.log"; fail "full run stopped (see $LOG/full.log); start again to resume"; }
  say "$(grep -E "FULL (ok=|nothing)" "$LOG/full.log" | tail -n 1 | cut -d' ' -f3-)"
  if [ "$SCOPE" = all ]; then
    step "full run: null pairs on GPUs $GPUS (obs + control are complete: score_radmatch.py --scope obs+control) | $est"
    drv --scope all --phase full >> "$LOG/full.log" 2>&1 || { tail -n 5 "$LOG/full.log"; fail "full run stopped (see $LOG/full.log); start again to resume"; }
    say "$(grep -E "FULL (ok=|nothing)" "$LOG/full.log" | tail -n 1 | cut -d' ' -f3-)"
  fi
  stop_servers
  fi
  step "summaries"
  "$PY" "$DRIVER" --inputs "$INPUTS" --out "$OUT" --model "$SERVED" --finalize > "$LOG/finalize.log" 2>&1 \
    || say "RadMatch's own summaries failed (see $LOG/finalize.log); the per-pair records are complete"
  step "done ($("$PY" "$DRIVER" --inputs "$INPUTS" --out "$OUT" --plan | sed -n 's/^SUMMARY //p'); $(date '+%F %T')); next: python3 $HERE/score_radmatch.py"
  rm -f "$PIDF"
}

case "${1:-start}" in
  start)
    mkdir -p "$LOG"
    if [ -f "$PIDF" ] && alive "$(cat "$PIDF")"; then echo "already running (process group $(cat "$PIDF")); stop it first"; exit 1; fi
    if servers_alive; then echo "judge servers of an earlier run are still up: bash $HERE/run_radmatch.sh stop"; exit 1; fi
    command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 || { echo "no GPU visible (run on the GPU host)" >&2; exit 1; }
    [ -s "$INPUTS" ] || { echo "missing $INPUTS" >&2; exit 1; }
    rm -f "$PIDF"
    setsid nohup bash "$HERE/run_radmatch.sh" _main >> "$LOG/main.log" 2>&1 < /dev/null &
    for _ in 1 2 3 4 5 6 7 8 9 10; do [ -s "$PIDF" ] && break; sleep 0.5; done
    echo "started (process group $(cat "$PIDF" 2>/dev/null)) on GPUs $GPUS, scope $SCOPE, judge precision $PRECISION."
    echo "Status: bash $HERE/run_radmatch.sh status      Log: $LOG/main.log"
    ;;
  _main) main ;;
  status)
    echo "step: $(cat "$STEP" 2>/dev/null)"
    if [ -f "$PIDF" ] && alive "$(cat "$PIDF")"; then echo "running (process group $(cat "$PIDF"))"; else echo "not running"; fi
    if [ -f "$SRV" ]; then while read -r g port pid; do
      echo "judge GPU $g port $port: $(health "$port" && echo ready || { kill -0 "$pid" 2>/dev/null && echo loading || echo down; })"
    done < "$SRV"; fi
    [ -x "$PY" ] && [ -d "$OUT" ] && "$PY" "$DRIVER" --inputs "$INPUTS" --out "$OUT" --plan 2>/dev/null
    for f in "$LOG"/full.log "$LOG"/timing.log "$LOG"/smoke.log; do
      [ -f "$f" ] && { echo "$(basename "$f"): $(grep -E "pairs/s|nothing to do|ABORT|MISMATCH" "$f" | tail -n 1)"; break; }
    done
    grep -h "ESTIMATE" "$LOG/timing.log" 2>/dev/null | sed 's/^[0-9-]* [0-9:]* //'
    ;;
  stop)
    if { [ -f "$PIDF" ] && alive "$(cat "$PIDF")"; } || servers_alive; then
      pg=$(cat "$PIDF" 2>/dev/null); [ -n "$pg" ] && kill -TERM -- "-$pg" 2>/dev/null
      stop_servers
      for _ in $(seq 1 10); do [ -n "$pg" ] && alive "$pg" || break; sleep 1; done
      [ -n "$pg" ] && alive "$pg" && kill -KILL -- "-$pg" 2>/dev/null
      rm -f "$PIDF"; echo stopped > "$STEP"; echo "stopped (judged pairs are kept; start resumes)"
    else rm -f "$PIDF" "$SRV"; echo "not running"; fi
    ;;
  *) sed -n '2,26p' "$0"; exit 2 ;;
esac
