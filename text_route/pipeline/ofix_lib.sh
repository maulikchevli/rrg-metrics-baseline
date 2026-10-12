# sourced by orchestrate_ofix.py jobs: paths, environment, judge helpers
REPO=/workspace/code
CODE=$REPO/text_route/pipeline
ROOT=$REPO/runs/symbolic_ofix
CT=$ROOT/ctrate; IH=$ROOT/inhouse; REP=$ROOT/reports; CK=$ROOT/ckpt; LOG=$ROOT/logs
RG=/workspace/code; RW=$RG/text_route/report_writer; PY=${PYTHON:-python}
RPY=$REPO/.venv/bin/python
MS=/workspace/code/shared/segmentation_inhouse; SYM=/workspace/code/text_route/inhouse; ARMDIR=/workspace/code/evaluation/inhouse_rate/arms
VD_OLD=/workspace/code/text_route/vista_worksheets/value_dump
MODEL2B=Qwen/Qwen3.5-2B-Base
JUDGE=Qwen/Qwen3-30B-A3B-FP8; VENV_JUDGE=/workspace/.venvs/vllm
CACHE=/workspace/.cache
export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 XDG_CACHE_HOME=$CACHE TMPDIR=$CACHE/tmp \
       MPLCONFIGDIR=$CACHE/mpl TRITON_CACHE_DIR=$CACHE/triton TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor \
       PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUTF8=1
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CT" "$IH" "$REP/ctrate" "$REP/inhouse" "$CK" "$LOG"
say() { echo "[$(date '+%F %T')] $*"; }
nrec() { ls "$1" 2>/dev/null | grep -c '\.json$'; }
export_arm() { "$PY" "$CODE/export_reports.py" "$ROOT" "$@"; }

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
