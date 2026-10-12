# Sourced by run.sh. MedARC arm paths; every cache / temp dir stays under baselines/_work.
# See PREPROCESSING.md for provenance.
ARM=medarc
ARM_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="$(cd "$ARM_DIR/.." && pwd)"
WORK="$BASE/_work"

PY="$WORK/envs/medarc/bin/python"                 # Python 3.11, torch 2.8.0+cu128, transformers 5.3.0 (official pins)
export MEDARC="$WORK/third_party/medarc"           # AbsterZhu/MedARC @ f410800
# MedARC's documented layout: MedARC/3DINO/{precompute_3dino_med_align.py, dinov2/, 3dino_vit_weights.pth};
# dinov2/ links to AICONSlab/3DINO @ 85bd443, the weights to AICONSlab/3DINO-ViT @ 8a00a2b (gated).
export THREE_DINO_ROOT="$MEDARC/3DINO"
# Released CT-RATE checkpoints (Google Drive "output/"): stage-2 full model = MODEL_BASE, stage-3 LoRA = MODEL_PATH
export MODEL_BASE="$WORK/medarc_drive/output/ct_stage_2"
export MODEL_PATH="$WORK/medarc_drive/output/ct_stage_3/checkpoint-4600"
export PYTHONPATH="$MEDARC/Qwen-VL-Series-Finetune/src:$MEDARC/Qwen-VL-Series-Finetune/src/eval${PYTHONPATH:+:$PYTHONPATH}"

export TMPDIR="$WORK/tmp/$ARM"
export XDG_CACHE_HOME="$WORK/cache/$ARM/xdg"
export TRITON_CACHE_DIR="$WORK/cache/$ARM/triton"
export TORCHINDUCTOR_CACHE_DIR="$WORK/cache/$ARM/inductor"
export CUDA_CACHE_PATH="$WORK/cache/$ARM/cuda"
export HF_HOME="$WORK/cache/$ARM/hf"
export MPLCONFIGDIR="$WORK/cache/$ARM/mpl"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$HF_HOME" "$MPLCONFIGDIR"
