# Sourced (not executed) by setup_env.sh and run.sh.
# Keeps every cache / temp dir under baselines/_work (the root FS is nearly full)
# and defines the arm's paths. Model weights go to the user's HF_HOME on /workspace.

ASTRA_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$ASTRA_HERE")"
WORK="$BASE/_work"
ARM=astra

ENV_DIR="$WORK/envs/$ARM"
PY="$ENV_DIR/bin/python"
REPO_DIR="$WORK/third_party/$ARM"          # official clone (pinned commit, see setup_env.sh)
HF_SMALL="$WORK/hf_small/$ARM"             # small HF files (configs/tokenizer) for offline checks
UV="${UV:-uv}"

_T="$WORK/tmp/$ARM"
export TMPDIR="$_T"
export UV_CACHE_DIR="$WORK/uv-cache"
export UV_PYTHON_INSTALL_DIR="$WORK/uv-python"
export UV_PYTHON_PREFERENCE=only-managed
export PIP_CACHE_DIR="$_T/pip"
export XDG_CACHE_HOME="$_T/xdg-cache"
export TRITON_CACHE_DIR="$_T/triton"
export TORCH_EXTENSIONS_DIR="$_T/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="$_T/inductor"
export TORCH_HOME="$_T/torch_home"
export CUDA_CACHE_PATH="$_T/nv_compute_cache"
export MPLCONFIGDIR="$_T/mpl"
export IPYTHONDIR="$_T/ipython"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-0}"
# The user's HF cache lives on /workspace; respect an explicit HF_HOME.
export HF_HOME="${HF_HOME:-/workspace/data/hf_cache}"
mkdir -p "$TMPDIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" \
         "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_HOME" \
         "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$IPYTHONDIR"

# huggingface_hub fails with a socksio ImportError when SOCKS proxy variables are set;
# the HTTP(S) proxy variables (if any) are sufficient.
unset ftp_proxy FTP_PROXY all_proxy ALL_PROXY grpc_proxy
