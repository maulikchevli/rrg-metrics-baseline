# sourced by orchestrate_imaging.py jobs: environment + CTFB judge helpers. Own copy of text_route/pipeline/ofix_lib.sh's
# parts (that code and runs/symbolic_ofix belong to the symbolic re-run: never written by us); judge logs go to our logs/.
REPO=/workspace/code
LOG=$REPO/image_route/inhouse/logs
RPY=$REPO/.venv/bin/python
MS=/workspace/code/shared/segmentation_inhouse; ARMDIR=/workspace/code/evaluation/inhouse_rate/arms
JUDGE=Qwen/Qwen3-30B-A3B-FP8; VENV_JUDGE=/workspace/.venvs/vllm
CACHE=/workspace/.cache
export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME=$CACHE TMPDIR=$CACHE/tmp \
       MPLCONFIGDIR=$CACHE/mpl TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$LOG"
say() { echo "[$(date '+%F %T')] $*"; }

# start_judges <gpu csv> <port0> <served-name|-> ; sets JUDGE_URLS (comma list) and JUDGE_PIDS; cleanup via stop_judges
JUDGE_PIDS=()
start_judges() {
  local gpus=$1 port0=$2 served=$3 i=0 g port jc=/workspace/code/baselines/_work/cache/vllm_judge
  mkdir -p $jc/{vllm,triton,inductor,torch,nv,flashinfer,torch_extensions}
  JUDGE_URLS=""; JUDGE_PIDS=()
  for g in ${gpus//,/ }; do
    port=$((port0 + i)); i=$((i + 1))
    mkdir -p "/dev/shm/vllm_tmp_$(id -un)_$port"
    ( export XDG_CACHE_HOME=$jc VLLM_CACHE_ROOT=$jc/vllm TRITON_CACHE_DIR=$jc/triton TORCHINDUCTOR_CACHE_DIR=$jc/inductor \
             TORCH_HOME=$jc/torch CUDA_CACHE_PATH=$jc/nv FLASHINFER_WORKSPACE_BASE=$jc/flashinfer \
             TORCH_EXTENSIONS_DIR=$jc/torch_extensions TMPDIR=/dev/shm/vllm_tmp_$(id -un)_$port \
             CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8} PATH=$VENV_JUDGE/bin:${CUDA_HOME:-/usr/local/cuda-12.8}/bin:$PATH \
             CUDA_VISIBLE_DEVICES=$g CUDA_DEVICE_ORDER=PCI_BUS_ID
      args=(--model "$JUDGE" --port "$port" --gpu-memory-utilization "${JUDGE_UTIL:-0.85}" --max-model-len 16384)
      [ "$served" != "-" ] && args+=(--served-model-name "$served")
      exec "$VENV_JUDGE/bin/python" -m vllm.entrypoints.openai.api_server "${args[@]}" ) > "$LOG/judge_${port}.log" 2>&1 &
    JUDGE_PIDS+=($!)
    sleep 10
  done
  local t up
  for t in $(seq 1 120); do
    up=0; i=0
    for g in ${gpus//,/ }; do curl -sf "http://127.0.0.1:$((port0 + i))/v1/models" > /dev/null && up=$((up + 1)); i=$((i + 1)); done
    [ "$up" -eq "$i" ] && break
    sleep 10
  done
  i=0
  for g in ${gpus//,/ }; do
    curl -sf "http://127.0.0.1:$((port0 + i))/v1/models" > /dev/null && JUDGE_URLS="${JUDGE_URLS:+$JUDGE_URLS,}http://127.0.0.1:$((port0 + i))/v1"
    i=$((i + 1))
  done
  say "judges up: ${JUDGE_URLS:-none}"
  [ -n "$JUDGE_URLS" ]
}
stop_judges() { [ ${#JUDGE_PIDS[@]} -gt 0 ] && kill "${JUDGE_PIDS[@]}" 2>/dev/null; sleep 5; [ ${#JUDGE_PIDS[@]} -gt 0 ] && kill -9 "${JUDGE_PIDS[@]}" 2>/dev/null; JUDGE_PIDS=(); }

# 2026-10-11 14:20: rate_ jobs run `bash /workspace/code/evaluation/inhouse_rate/run_german_f1.sh` ($MS is used nowhere else at job runtime). Point them at
# rate_shim/, a copy of the original script that only adds --batch-size 8192 to the RATE client (default 1024). Each 1024 batch waited
# on its slowest request, so the 4-GPU judge ran no faster than 1 GPU (~20 s/batch either way). Grouping only: same prompts/judge/sampling.
MS=$REPO/image_route/inhouse/rate_shim
