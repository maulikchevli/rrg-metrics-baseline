# Sourced by setup_env.sh / run.sh: paths + cache hygiene for the reg2rg arm.
# Every cache / temp dir points under baselines/_work (root FS is ~98% full);
# model weights go to the user's HF_HOME on /workspace.
ARM=reg2rg
ARM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$ARM_DIR/.." && pwd)"
WORK="$BASE/_work"
ENV_DIR="$WORK/envs/$ARM"
PY="$ENV_DIR/bin/python"
CLONE="$WORK/third_party/$ARM"
HF_SMALL="$WORK/hf_small/$ARM"
DATA_DIR="$WORK/data/$ARM"                 # extracted RadGenome region masks (+ optional preproc cache)
UV="${UV:-$(command -v uv 2>/dev/null || echo uv)}"

# Official Reg2RG pin (github.com/zhi-xuan-chen/Reg2RG, HEAD as of 2025-06-28).
REG2RG_REPO=https://github.com/zhi-xuan-chen/Reg2RG.git
REG2RG_COMMIT=7d94b3490d563e0162eb93fda40b4356155419d1

export TMPDIR="$WORK/tmp/$ARM"
export PYTHONUTF8=1   # the user's job environment defaults Python 3.9 to ASCII; the authors' CSV is UTF-8
export UV_CACHE_DIR="$WORK/uv-cache"
export UV_PYTHON_INSTALL_DIR="$WORK/uv-python"
export PIP_CACHE_DIR="$WORK/tmp/$ARM/pip"
export XDG_CACHE_HOME="$WORK/cache/$ARM/xdg"
export TRITON_CACHE_DIR="$WORK/cache/$ARM/triton"
export TORCH_EXTENSIONS_DIR="$WORK/cache/$ARM/torch_extensions"
export TORCH_HOME="$WORK/cache/$ARM/torch"
export CUDA_CACHE_PATH="$WORK/cache/$ARM/nv"       # CUDA JIT cache (default ~/.nv)
export MPLCONFIGDIR="$WORK/cache/$ARM/mpl"
export NUMBA_CACHE_DIR="$WORK/cache/$ARM/numba"
export PYTHONPYCACHEPREFIX="$WORK/cache/$ARM/pycache"
export WANDB_DIR="$WORK/tmp/$ARM/wandb"
export WANDB_MODE=disabled
export HF_HOME="${HF_HOME:-/workspace/data/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
# transformers 4.28 migrates/stamps its cache dir on import; keep that out of the shared HF cache
export TRANSFORMERS_CACHE="$WORK/cache/$ARM/transformers"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR" \
         "$TORCH_HOME" "$TRANSFORMERS_CACHE" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$PYTHONPYCACHEPREFIX" \
         "$WANDB_DIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR" "$WORK/envs" "$WORK/third_party" \
         "$HF_SMALL" "$DATA_DIR"

# huggingface_hub fails with a socksio ImportError when SOCKS proxy vars are set.
unset ftp_proxy FTP_PROXY all_proxy ALL_PROXY grpc_proxy
