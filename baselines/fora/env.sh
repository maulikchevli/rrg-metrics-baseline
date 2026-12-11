# Sourced (bash) by every FORA job: pinned sources, weights, envs and cache dirs.
# FORA (Er et al., arXiv 2611.32823, github.com/forithmus/FORA) = 3-D DINO ViT-L encoder + organ-routed MIL classifier
# (1,028 findings, CADS organ masks) + Gemma-4-31B-it LoRA writer. Weights: HF dataset Forithmus/FORA (gated) @ HF_REV,
# folder weights/ (ct/, gemma-4-31B-it/, dinov2-large/), sha256-verified against inference/weights.json, on /workspace/data.
ARM=fora
FORA_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$FORA_HERE/.." && pwd)"                 # baselines/
REPO="$(cd "$BASE/.." && pwd)"                      # vlm_rrg/
WORK="$BASE/_work"

FORA_REPO="$WORK/third_party/fora"                  # github.com/forithmus/FORA
FORA_COMMIT=7d5b7c1d3d722d75b8396f7b9e968cbfb6884ef1
DINOV3_REPO="$WORK/third_party/fora_dinov3"         # github.com/facebookresearch/dinov3 (FORA: "commit 6876159", on PYTHONPATH)
DINOV3_COMMIT=6876159a11b4df116f30f667f8c9888617df0751
CADS_REPO="$WORK/third_party/fora_cads"             # github.com/murong-xu/CADS (organ masks, tasks 551-559)
CADS_COMMIT=120d6789d5960a05c25e7fb58e41436364e25804
HF_REPO=Forithmus/FORA
HF_REV=42772df7fa714cd35abd3c4245e3de9e44916f2f

FORA_WEIGHTS=/workspace/checkpoints/fora/weights      # moved there 2026-11-29 (move_weights.sh), 41 files sha256-verified
export CADS_WEIGHTS_PATH=/workspace/checkpoints/cads  # CADS release weights (default "reference" variant, as FORA's command)

ENV_DIR="$WORK/envs/fora"                           # python 3.12, torch 2.12.0+cu130, transformers 5.8.0, peft 0.19.1
PY="$ENV_DIR/bin/python"
CADS_ENV="$WORK/envs/fora_cads"                     # python 3.11, torch 2.5.1+cu124, CADS -e (nnunetv2 2.5.2, numpy < 2)
CADS_PY="$CADS_ENV/bin/python"
UV="${UV:-uv}"                # uv 0.11 (the own uv 0.7.13 also works: no --no-bin used)
[ -x "$UV" ] || UV=uv

ARM_CACHE="$WORK/cache/$ARM"
export TMPDIR="$WORK/tmp/$ARM"
export UV_CACHE_DIR="$WORK/uv-cache"
export UV_PYTHON_INSTALL_DIR="$WORK/uv-python"
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="$TMPDIR/pip-cache"
export XDG_CACHE_HOME="$ARM_CACHE/xdg"
export TRITON_CACHE_DIR="$ARM_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$ARM_CACHE/inductor"
export TORCH_EXTENSIONS_DIR="$ARM_CACHE/torch_extensions"
export CUDA_CACHE_PATH="$ARM_CACHE/cuda"
export MPLCONFIGDIR="$ARM_CACHE/mpl"
export TORCH_HOME="$ARM_CACHE/torch"
export HF_HOME="$ARM_CACHE/hf_home"
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
# fora package + DINOv3 (not on PyPI) + the official CT inference modules (ct_inputs, ct_pipeline)
export PYTHONPATH="$FORA_REPO:$DINOV3_REPO:$FORA_REPO/inference/ct:$BASE${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$TMPDIR" "$ARM_CACHE" 2>/dev/null || true
