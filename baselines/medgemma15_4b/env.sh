# Sourced by setup_env.sh and run.sh (bash). Defines the arm's paths and points every
# cache / temp dir under baselines/_work (the root FS is nearly full; never
# write to $HOME, ~/.cache or /tmp). Model weights go to the user's HF_HOME on /workspace.
ARM=medgemma15_4b
ARM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$ARM_DIR/.." && pwd)"
WORK="$BASE/_work"
ENV_DIR="$WORK/envs/$ARM"
PY="$ENV_DIR/bin/python"
CLONE="$WORK/third_party/$ARM"
HF_SMALL="$WORK/hf_small/$ARM"
ARM_CACHE="$WORK/cache/$ARM"

# Official code: github.com/google-health/medgemma (HEAD of main on 2026-10-10).
OFFICIAL_REPO_URL=https://github.com/google-health/medgemma.git
OFFICIAL_COMMIT=a60a66024f6153496dfa9490dba12d4f1fbd092e
# Official weights: huggingface.co/google/medgemma-1.5-4b-it (gated, "Acknowledge license").
MODEL_ID=google/medgemma-1.5-4b-it
MODEL_REVISION=91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b

export TMPDIR="$WORK/tmp/$ARM"
export UV_CACHE_DIR="$WORK/uv-cache"
export UV_PYTHON_INSTALL_DIR="$WORK/uv-python"
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="$WORK/tmp/$ARM/pip-cache"
export XDG_CACHE_HOME="$ARM_CACHE/xdg"
export TRITON_CACHE_DIR="$ARM_CACHE/triton"
export TORCHINDUCTOR_CACHE_DIR="$ARM_CACHE/inductor"
export TORCH_EXTENSIONS_DIR="$ARM_CACHE/torch_extensions"
export CUDA_CACHE_PATH="$ARM_CACHE/cuda"
export MPLCONFIGDIR="$ARM_CACHE/mpl"
export TORCH_HOME="$ARM_CACHE/torch"
export HF_HOME="${HF_HOME:-/workspace/data/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX="$ARM_CACHE/pycache"   # keep __pycache__ out of the code dir
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
         "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TORCH_HOME"

# huggingface_hub fails with a socksio ImportError when SOCKS proxy vars are set;
# run hub calls through this wrapper (HTTP(S) proxies are kept).
hf_env() { env -u ftp_proxy -u FTP_PROXY -u all_proxy -u ALL_PROXY -u grpc_proxy "$@"; }
