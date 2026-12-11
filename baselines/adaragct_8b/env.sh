# Sourced (bash) by every AdaRAG-CT job: paths, pins and cache dirs (all under baselines/_work; never $HOME,
# ~/.cache or /tmp). The code is the pinned GitHub clone; the HF bundle (weights, embeddings, retrieval DB, released
# predictions) is a separate dir laid out like the repo root, and is the working directory of every official call
# (inference_rag.py uses relative data/... and results/... paths).
ARM=adaragct_8b
ARM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$ARM_DIR/.." && pwd)"                    # baselines/
REPO="$(cd "$BASE/.." && pwd)"
WORK="$BASE/_work"
ENV_DIR="$WORK/envs/$ARM"
PY="$ENV_DIR/bin/python"
CLONE="$WORK/third_party/adaragct"                  # github.com/renjie-liang/Adaptive-RAG-for-3DCT-Report-Generation
CLONE_COMMIT=df78b3697d1dd178be2a81ca94e1a589753d55c2
VISD_CLONE="$WORK/third_party/adaragct_visdboost"   # github.com/alibaba-damo-academy/ViSD-Boost (code; reference only)
VISD_COMMIT=42d18a9c3d389284ae003326ec32c245f49c3608
FVLM_CLONE="$WORK/third_party/adaragct_fvlm"        # github.com/alibaba-damo-academy/fVLM (data scripts; reference only)
FVLM_COMMIT=723a1f978a37c4dcce52b3f0562b926c0dc1c5c1
CTCLIP_DIR=/workspace/code/CT-CLIP   # CT-CLIP @ a2a155c (transformer_maskgit CTViT)
CTVIT_CKPT=/workspace/data
BUNDLE="$WORK/hf_adaragct"                          # huggingface.co/LiangRenjie/AdaRAG-CT @ HF_REV, repo layout
HF_REPO=LiangRenjie/AdaRAG-CT
HF_REV=b6a67a1f58107412a83fc0fc5103b97719806607
VISD_OFFICIAL="$BUNDLE/visdboost_official"          # ViSD-Boost GitHub-LFS checkpoint.pth + checkpoint_vqvae.pth
ARM_CACHE="$WORK/cache/$ARM"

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
# Only microsoft/BiomedVLP-CXR-BERT-specialized is resolved through the hub cache (retriever text encoder and the
# ViSD tokenizer/config); download.py copies the complete snapshot here. Everything else loads from local paths.
export HF_HOME="$BUNDLE/hf_home"
export HF_HUB_DISABLE_TELEMETRY=1
# offline by default (the launcher sets these for non-net jobs anyway; manual run.sh calls get the same behaviour).
# download.py (the only networked step besides build_env.sh) does not source this file.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
export NLTK_DATA="$ARM_CACHE/nltk_data"             # unused: infer.py turns nltk.download into a no-op
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}   # up to 20 processes share the host
# torch >= 2.6 defaults torch.load(weights_only=True); the official loaders (best_e2e.pth, ViSD checkpoints, CTViT,
# projector.pt) were written for full unpickling. Every such file is hash-pinned by download.py / a pinned path.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX="$ARM_CACHE/pycache"
export ADARAG_BUNDLE="$BUNDLE" ADARAG_CLONE="$CLONE" ADARAG_CTCLIP_DIR="$CTCLIP_DIR" ADARAG_CTVIT_CKPT="$CTVIT_CKPT"
export ADARAG_VISD_OFFICIAL="$VISD_OFFICIAL"
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" \
         "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TORCH_HOME" "$HF_HOME" 2>/dev/null || true
