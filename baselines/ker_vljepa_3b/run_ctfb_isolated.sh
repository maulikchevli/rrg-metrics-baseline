#!/usr/bin/env bash
# COPY of evaluation/ctfinebench_judge/run_ctfb.sh (2026-10-11) for Ker-VLJEPA-3B: output dir CTFB_OUT (default ci/ctfb_kervljepa),
# so the shared ci/ctfb/bootstrap/ctfb_ci.json (other baselines) is never rewritten. Called by resume_gpus.sh score.
# Fire-and-forget CTFB for the external baselines: start one Qwen3-30B-A3B-FP8 judge (vLLM, the
# vllm_env, model in /workspace/data/hf_cache) per GPU, wait until they answer, score every arm with the
# calls spread round-robin over the judges, then stop them.
#
#   bash run_ctfb.sh                                     # detaches; log: runs/external_baselines/ci/ctfb/run.log
#   GPUS=0,1,2,3 GPU_MEM_UTIL=0.40 ARMS="astra medgemma15_4b" bash run_ctfb.sh
#
# GPU_MEM_UTIL = share of each GPU a judge may take (0.40 = ~37 GB, fits next to running jobs; 0.9 on idle
# GPUs). Judges that fail to start are dropped; the run needs at least one. Re-running resumes (cache).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$HERE")"
REPO="$(dirname "$BASE")"
OUT="${CTFB_OUT:-$REPO/runs/external_baselines/ci/ctfb_kervljepa}"   # own dir: ci_ctfb rewrites ctfb_ci.json with only the arms given
mkdir -p "$OUT"
if [ "${1:-}" != "--foreground" ]; then
  setsid nohup bash "$0" --foreground >> "$OUT/run.log" 2>&1 < /dev/null &
  echo "started (pid $!). Log: tail -f $OUT/run.log"
  exit 0
fi

GPUS=${GPUS:-0,1,2,3}
PORT0=${PORT0:-8000}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.40}
ARMS=${ARMS:-medgemma15_4b astra clinfusion_8b reg2rg reg2rg_authors adaragct_8b adaragct_base_8b}
VENV=/workspace/.venvs/vllm
MODEL=Qwen/Qwen3-30B-A3B-FP8
CACHE="$BASE/_work/cache/vllm_judge"
say() { echo "[$(date '+%F %T')] $*"; }

IFS=, read -ra GPU_LIST <<< "$GPUS"
say "=== CTFB run: arms=[$ARMS] judges on GPUs [$GPUS] util $GPU_MEM_UTIL"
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
    exec "$VENV/bin/python" -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name qwen \
      --port "$port" --gpu-memory-utilization "$GPU_MEM_UTIL" --max-model-len 16384
  ) > "$OUT/judge_server_gpu$g.log" 2>&1 &
  pids+=($!); ports+=($port)
  say "judge on GPU $g -> port $port (pid $!; log $OUT/judge_server_gpu$g.log)"
  sleep 15   # stagger weight loading
done
trap 'kill "${pids[@]}" 2>/dev/null; sleep 5; kill -9 "${pids[@]}" 2>/dev/null' EXIT

say "waiting for the judges"
for t in $(seq 1 120); do
  pending=0
  for i in "${!pids[@]}"; do
    kill -0 "${pids[$i]}" 2>/dev/null || continue
    curl -sf "http://127.0.0.1:${ports[$i]}/v1/models" > /dev/null || pending=$((pending + 1))
  done
  [ "$pending" -eq 0 ] && break
  sleep 10
done
urls=()
for i in "${!pids[@]}"; do
  if curl -sf "http://127.0.0.1:${ports[$i]}/v1/models" > /dev/null; then
    urls+=("http://127.0.0.1:${ports[$i]}/v1")
  else
    say "judge on GPU ${GPU_LIST[$i]} is not serving (dropped):"; tail -n 5 "$OUT/judge_server_gpu${GPU_LIST[$i]}.log"
  fi
done
[ "${#urls[@]}" -gt 0 ] || { say "no judge came up"; exit 1; }
say "judge ready: ${#urls[@]} server(s): ${urls[*]}"

specs=()
for a in $ARMS; do specs+=("$a=$REPO/runs/external_baselines/ctrate/$a/reports.csv"); done
PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 "$REPO/.venv/bin/python" -u "$BASE/ctfb_judge/score_ctfb.py" "$OUT" \
  "$(IFS=,; echo "${urls[*]}")" "${specs[@]}"
rc=$?
say "=== CTFB scoring exit $rc; results: $OUT/bootstrap/ctfb_ci.json"
exit $rc
