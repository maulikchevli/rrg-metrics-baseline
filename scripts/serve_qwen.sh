#!/usr/bin/env bash
# =============================================================================
# Serve Qwen3-30B-A3B-FP8 on vLLM with EVERY cache pinned to /workspace.
#
# WHY: a bare `vllm serve` scatters caches onto the 98 GB OS root (/, ~8 GB free)
# — Triton -> ~/.triton, Inductor -> /tmp, vLLM -> ~/.cache/vllm, CUDA PTX -> ~/.nv,
# and HF would even re-download the 30 GB model to ~/.cache/huggingface. Root fills
# and the serve dies with `OSError: [Errno 28] No space left on device` (this has
# already happened once). Below, every cache points at /workspace and a preflight
# REFUSES to launch if any of them still resolves onto the root device.
# See memory feedback_caches_on_tank.
#
#   bash scripts/serve_qwen.sh                     # GPU 0, port 8000 (foreground)
#   GPU=1 PORT=8001 bash scripts/serve_qwen.sh     # override device / port
#   DRY=1 bash scripts/serve_qwen.sh               # set env + run checks, DON'T launch
#   tmux new -s qwen 'bash scripts/serve_qwen.sh'  # keep it alive after logout
#
# Then, in a SEPARATE shell, run the number-masked writer against it:
#   cd /workspace/code/runs/legacy_eval \
#     && mkdir -p /workspace/.cache/tmp \
#     && TMPDIR=/workspace/.cache/tmp .venv/bin/python report_writer/writer.py \
#        --backend vllm --base-url http://localhost:${PORT:-8000}/v1 --model qwen
# =============================================================================
set -uo pipefail

REPO="/workspace/code"
# The vllm_env console scripts still carry a shebang from the OLD project path
# (report_generation, pre-move) whose interpreter is gone -> running
# `vllm` directly fails "cannot execute: required file not found". So invoke the
# launcher THROUGH the working interpreter (a valid symlink), bypassing the shebang.
VLLM_PY="${REPO}/vllm_env/bin/python"     # working python (uv cpython symlink)
VLLM="${REPO}/vllm_env/bin/vllm"          # vllm 0.19.1 CLI launcher (dead shebang)
MODEL="${MODEL:-Qwen/Qwen3-30B-A3B-FP8}"
SERVED="${SERVED:-qwen}"
GPU="${GPU:-0}"
PORT="${PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.9}"
MAX_LEN="${MAX_LEN:-16384}"
REASONING_PARSER="${REASONING_PARSER:-}"   # e.g. 'qwen3' — separates <think> into reasoning_content so it
                                           # never leaks into the report. OFF by default (don't touch the judge).
DRY="${DRY:-0}"

# --- caches -> /workspace -----------------------------------------------------------
# Model weights are SHARED + world-writable under /workspace/data/hf_cache (identical
# across users); compile/kernel caches are user-specific under /workspace/.cache.
CACHE="/workspace/.cache"
export HF_HOME="/workspace/data/hf_cache"
export XDG_CACHE_HOME="${CACHE}"                    # flashinfer/outlines/misc ~/.cache
export VLLM_CACHE_ROOT="${CACHE}/vllm"              # torch.compile / cudagraph artifacts
export TRITON_CACHE_DIR="${CACHE}/triton"           # the one that killed it before
export TORCHINDUCTOR_CACHE_DIR="${CACHE}/inductor"
export TORCH_HOME="${CACHE}/torch"
export CUDA_CACHE_PATH="${CACHE}/nv"                # CUDA PTX JIT (~/.nv)
# flashinfer's GDN JIT cache/jit/cubins default to $HOME/.cache/flashinfer, and $HOME IS ON ROOT
# (only ~14 GB free); it IGNORES XDG_CACHE_HOME, so redirect it explicitly. Same for torch's cpp_extension JIT.
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-/workspace/.cache}"   # -> .cache/flashinfer under it
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${CACHE}/torch_extensions}"
export TMPDIR="/dev/shm/vllm_tmp"                   # 756 GB tmpfs, NOT /tmp on root
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # reduce init-time fragmentation OOM
# Gated-Delta-Net models (Qwen3.5/3.6) make flashinfer JIT-compile the GDN kernel at runtime via
# ninja + nvcc. We invoke vllm_env/bin/python DIRECTLY, so vllm_env/bin is NOT on PATH and neither is
# CUDA's bin — the engine then dies "FileNotFoundError: ninja". Put both on PATH + set CUDA_HOME.
# (Harmless for the 30B-A3B judge, which doesn't JIT.) Compiled kernels cache in FLASHINFER_WORKSPACE_BASE (tank-1).
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="${REPO}/vllm_env/bin:${CUDA_HOME}/bin:${PATH}"
export CUDA_VISIBLE_DEVICES="${GPU}"
mkdir -p "${VLLM_CACHE_ROOT}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" \
         "${TORCH_HOME}" "${CUDA_CACHE_PATH}" "${TMPDIR}" "${CACHE}/tmp" \
         "${FLASHINFER_WORKSPACE_BASE}/.cache/flashinfer" "${TORCH_EXTENSIONS_DIR}" 2>/dev/null

# --- preflight: nothing may live on the root device ------------------------------
root_dev="$(df -P / | awk 'NR==2{print $1}')"
fail=0
check_offroot() {   # $1=label  $2=path
  local dev; dev="$(df -P "$2" 2>/dev/null | awk 'NR==2{print $1}')"
  if [[ -z "${dev}" ]]; then
    echo "  [!] ${1}: cannot stat ${2}"; fail=1
  elif [[ "${dev}" == "${root_dev}" ]]; then
    echo "  [X] ${1} -> ${2} is on ROOT (${root_dev}) — refusing"; fail=1
  else
    echo "  [ok] ${1} -> ${2}  (${dev})"
  fi
}
echo "== cache preflight (root device = ${root_dev}) =="
check_offroot HF_HOME                 "${HF_HOME}"
check_offroot VLLM_CACHE_ROOT         "${VLLM_CACHE_ROOT}"
check_offroot TRITON_CACHE_DIR        "${TRITON_CACHE_DIR}"
check_offroot TORCHINDUCTOR_CACHE_DIR "${TORCHINDUCTOR_CACHE_DIR}"
check_offroot TORCH_HOME              "${TORCH_HOME}"
check_offroot CUDA_CACHE_PATH         "${CUDA_CACHE_PATH}"
check_offroot TMPDIR                  "${TMPDIR}"
check_offroot FLASHINFER              "${FLASHINFER_WORKSPACE_BASE}/.cache/flashinfer"
check_offroot TORCH_EXTENSIONS        "${TORCH_EXTENSIONS_DIR}"
[[ -x "${VLLM_PY}" ]] || { echo "  [X] python not executable at ${VLLM_PY}"; fail=1; }
[[ -f "${VLLM}" ]]    || { echo "  [X] vllm launcher missing at ${VLLM}"; fail=1; }
MODEL_DIR="${HF_HOME}/hub/models--${MODEL//\//--}"
if [[ -d "${MODEL_DIR}" ]]; then
  echo "  [ok] model cached: ${MODEL_DIR}"
else
  echo "  [!] ${MODEL} not under ${HF_HOME}/hub — vLLM will DOWNLOAD it (to HF_HOME, on /workspace)"
fi
if (( fail )); then echo "PREFLIGHT FAILED — not launching."; exit 1; fi

echo "== serving ${MODEL} as '${SERVED}' | GPU ${GPU} | port ${PORT} | util ${GPU_MEM_UTIL} | max-len ${MAX_LEN} =="
if [[ "${DRY}" == "1" ]]; then echo "DRY=1 — env set, checks passed, NOT launching."; exit 0; fi

# --- wait for the target GPU to actually have room (don't race a just-exited job) -------------
# vLLM aborts at startup if free VRAM < util*capacity; a job that just released may not have
# freed yet (this is exactly what failed the QBA-NLI init against the still-resident judge).
# Poll up to ~5 min. nvidia-smi shows PHYSICAL indices, so -i "${GPU}" is correct.
need_mib=$(awk "BEGIN{printf \"%d\", 94000*${GPU_MEM_UTIL}}")
for i in $(seq 1 30); do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "${GPU}" 2>/dev/null | head -1 | tr -dc '0-9')
  [[ -z "${free}" ]] && { echo "  [vram] nvidia-smi unavailable — skipping wait"; break; }
  [[ "${free}" -ge "${need_mib}" ]] && { echo "  [vram] GPU ${GPU} free=${free}MiB >= need ${need_mib}MiB — launching"; break; }
  echo "  [vram] GPU ${GPU} free=${free}MiB < need ${need_mib}MiB — waiting (${i}/30)"; sleep 10
done

# --- launch with retry: the engine-core init can fail transiently right as VRAM frees --------
for attempt in 1 2 3; do
  echo "== vLLM launch attempt ${attempt}/3 =="
  "${VLLM_PY}" "${VLLM}" serve "${MODEL}" \
    --served-model-name "${SERVED}" \
    --port "${PORT}" \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    ${REASONING_PARSER:+--reasoning-parser "${REASONING_PARSER}"} \
    --max-model-len "${MAX_LEN}" && break
  echo "!! vLLM serve exited nonzero (attempt ${attempt}/3) — retry in 25s"; sleep 25
done
