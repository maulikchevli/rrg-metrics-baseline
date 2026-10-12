# Sourced by run.sh. Ker-VLJEPA-3B arm paths; every cache / temp dir stays under baselines/_work
# (the root FS is nearly full). See PREPROCESSING.md for provenance.
ARM=ker_vljepa_3b
ARM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$ARM_DIR/.." && pwd)"
WORK="$BASE/_work"

# No env of its own: the ClinFusion env already has torch 2.8.0+cu128, transformers 4.57.0, timm 1.0.28
# and flash-attn 2.8.3. peft 0.18.1 (the version in the adapter config) sits in an overlay dir, so the
# ClinFusion env itself is untouched.
PY="$WORK/envs/clinfusion_8b/bin/python"
OVERLAY="$WORK/overlays/ker_vljepa_3b"

# Weights (snapshot_download into _work/hf_ker, pinned revisions):
#   Kentucky-Open-Science/Ker-VLJEPA-3B   @ 7c8780c13dbdc505915a8916f1bed404562811f0  (model.py + weights/)
#   IBI-CAAI/Guided-Chest-CT-LeJEPA       @ 3907b9921d3bf472ed902e54d189cbab1697d607  (ViT-L slice encoder)
#   unsloth/Llama-3.2-3B                  @ d4446454d87d51aa42e1fb174f25acc5f8762331  (ungated copy of
#                                            meta-llama/Llama-3.2-3B; Meta access request still pending)
export KER_DIR="$WORK/hf_ker/Ker-VLJEPA-3B"
export LEJEPA_DIR="$WORK/hf_ker/Guided-Chest-CT-LeJEPA"
export LLM_DIR="$WORK/hf_ker/Llama-3.2-3B"

export PYTHONPATH="$OVERLAY${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="$WORK/tmp/$ARM"
export XDG_CACHE_HOME="$WORK/cache/$ARM/xdg"
export TRITON_CACHE_DIR="$WORK/cache/$ARM/triton"
export TORCHINDUCTOR_CACHE_DIR="$WORK/cache/$ARM/inductor"
export CUDA_CACHE_PATH="$WORK/cache/$ARM/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONUTF8=1   # common/ctrate.py opens CSVs without an explicit encoding
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH"
