#!/usr/bin/env bash
# Run a command with Qwen3-30B-A3B-FP8 judges up (one vLLM server per GPU, as in ker_vljepa_3b/run_ctfb_isolated.sh), then
# stop them. The command sees JUDGE_URLS (comma list of http://127.0.0.1:<port>/v1) and runs under the shared judge lock.
#   GPUS=0,1,2,3 PORT0=8400 SERVED=qwen LOGDIR=<dir> bash judged.sh <command ...>
#   SERVED: --served-model-name ("qwen" for ctfb_judge/score_ctfb.py; empty = the model path, as score_inhouse_arms.py expects)
set -uo pipefail
GPUS=${GPUS:-0,1,2,3}; PORT0=${PORT0:-8400}; GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.5}; SERVED=${SERVED-qwen}   # 0.5: fits beside running jobs
LOGDIR=${LOGDIR:?}; mkdir -p "$LOGDIR"
EB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV=/workspace/.venvs/vllm; MODEL=Qwen/Qwen3-30B-A3B-FP8; CACHE="$EB/_work/cache/vllm_judge"
say(){ echo "[$(date '+%F %T')] $*"; }
exec 8>"$EB/../runs/external_baselines/judge.lock"; flock 8          # one judge stage at a time
IFS=, read -ra WANT <<< "$GPUS"
for t in $(seq 1 360); do                                   # use the GPUs with room for a judge (wait up to 6 h for one)
  GPU_LIST=($(nvidia-smi --query-gpu=index,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null |
    awk -F', *' -v w=" ${WANT[*]} " -v u="$GPU_MEM_UTIL" 'index(w, " " $1 " ") && $2 >= u * $3 + 2048 {print $1}'))
  [ "${#GPU_LIST[@]}" -gt 0 ] && break
  sleep 60
done
[ "${#GPU_LIST[@]}" -gt 0 ] || { say "no GPU with room for a judge"; exit 1; }
say "judges on GPUs ${GPU_LIST[*]} (util $GPU_MEM_UTIL)"
mkdir -p "$CACHE"/{vllm,triton,inductor,torch,nv,flashinfer,torch_extensions}
pids=(); ports=()
for i in "${!GPU_LIST[@]}"; do
  g=${GPU_LIST[$i]}; port=$((PORT0 + i))
  mkdir -p "/dev/shm/vllm_tmp_$(id -un)_$port"
  (
    export HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    export XDG_CACHE_HOME="$CACHE" VLLM_CACHE_ROOT="$CACHE/vllm" TRITON_CACHE_DIR="$CACHE/triton"
    export TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" TORCH_HOME="$CACHE/torch" CUDA_CACHE_PATH="$CACHE/nv"
    export FLASHINFER_WORKSPACE_BASE="$CACHE/flashinfer" TORCH_EXTENSIONS_DIR="$CACHE/torch_extensions"
    export TMPDIR="/dev/shm/vllm_tmp_$(id -un)_$port" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}" PATH="$VENV/bin:${CUDA_HOME:-/usr/local/cuda-12.8}/bin:$PATH"
    export CUDA_VISIBLE_DEVICES="$g" CUDA_DEVICE_ORDER=PCI_BUS_ID
    exec "$VENV/bin/python" -m vllm.entrypoints.openai.api_server --model "$MODEL" ${SERVED:+--served-model-name "$SERVED"} \
      --port "$port" --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 16384
  ) > "$LOGDIR/judge_gpu$g.log" 2>&1 &
  pids+=($!); ports+=($port); sleep 15
done
trap 'kill "${pids[@]}" 2>/dev/null; sleep 5; kill -9 "${pids[@]}" 2>/dev/null' EXIT
for t in $(seq 1 120); do
  pending=0
  for i in "${!pids[@]}"; do
    kill -0 "${pids[$i]}" 2>/dev/null || continue
    curl -sf "http://127.0.0.1:${ports[$i]}/v1/models" >/dev/null || pending=$((pending + 1))
  done
  [ "$pending" -eq 0 ] && break
  sleep 10
done
urls=()
for i in "${!pids[@]}"; do
  curl -sf "http://127.0.0.1:${ports[$i]}/v1/models" >/dev/null && urls+=("http://127.0.0.1:${ports[$i]}/v1")
done
[ "${#urls[@]}" -gt 0 ] || { say "no judge came up (logs $LOGDIR/judge_gpu*.log)"; exit 1; }
export JUDGE_URLS="$(IFS=,; echo "${urls[*]}")"
say "judges ready: $JUDGE_URLS; running: $*"
"$@"
rc=$?; say "command exit $rc"; exit $rc
