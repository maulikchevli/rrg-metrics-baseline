# Sourced by setup_env.sh / run.sh. Paths + cache hygiene: every cache and temp dir lives
# under baselines/_work/ (root FS is nearly full; never $HOME/.cache or /tmp).
ARM=clinfusion_8b
ARM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(dirname "$ARM_DIR")"
WORK="$BASE/_work"
ENV_DIR="$WORK/envs/$ARM"
PY="$ENV_DIR/bin/python"
REPO="$WORK/third_party/$ARM"
REPO_URL="https://github.com/alibaba-damo-academy/ClinFusion.git"
REPO_COMMIT="2db9d000f52479b42be75c952c1bac17d4868d07"   # HEAD of master (2026-08-31); custom_model/ + eval/ unchanged since the 2026-07-27 release
HF_SMALL="$WORK/hf_small/$ARM"
UV="${UV:-$(command -v uv 2>/dev/null || echo uv)}"

export UV_PYTHON_INSTALL_DIR="$WORK/uv-python"       # shared with the other arms
export UV_CACHE_DIR="$WORK/uv-cache"                 # shared with the other arms
export TMPDIR="$WORK/tmp/$ARM"                       # own subdir of the shared _work/tmp
export TEMP="$TMPDIR" TMP="$TMPDIR"
export PIP_CACHE_DIR="$WORK/tmp/$ARM/pip"
export XDG_CACHE_HOME="$WORK/cache/$ARM"
export XDG_CONFIG_HOME="$WORK/cache/$ARM/config"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"     # deepspeed's triton autotune cache too
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/nv"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export HF_HOME="${HF_HOME:-/workspace/data/hf_cache}"   # weights (on /workspace)
export HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1                     # keep the official clone pristine
export DS_BUILD_OPS=0                                  # deepspeed: no CUDA op pre-build (only imported, never used)
export ATTENTION_BACKEND=TORCH_SDPA                  # PE-3D attention backend = official default (custom_model/medical_vit/mae_v2.py:28)
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$TRITON_CACHE_DIR" \
         "$TORCH_EXTENSIONS_DIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" 2>/dev/null || true

# huggingface_hub fails with a socksio ImportError when SOCKS proxy vars are set.
hf_env() { env -u ftp_proxy -u FTP_PROXY -u all_proxy -u ALL_PROXY -u grpc_proxy -u GRPC_PROXY "$@"; }
