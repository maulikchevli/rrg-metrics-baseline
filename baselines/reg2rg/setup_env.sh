#!/usr/bin/env bash
# Build the Reg2RG inference env (idempotent; safe to re-run) and clone the official repo
# at the pinned commit.
#
#   bash baselines/reg2rg/setup_env.sh
#
# Pins = the authors' own env: Reg2RG requirements.txt @7d94b34 and the wandb run metadata
# shipped in the repo (scripts/wandb/run-2025*/files/{requirements.txt,wandb-metadata.json}):
#   python 3.9.23, torch 2.0.1, torchvision 0.15.2, transformers 4.28.1, tokenizers 0.13.3,
#   sentencepiece 0.1.99, peft 0.7.1, accelerate 0.25.0, monai 1.3.0, nibabel 5.1.0,
#   numpy 1.26.3, scipy 1.10.1, einops 0.8.0, einops-exts 0.0.4, safetensors 0.4.1, ...
# Deviation: torch/torchvision from the cu118 wheel index (2.0.1+cu118 / 0.15.2+cu118)
# instead of the PyPI default (+cu117): the cu117 build has no sm_90 kernels (our GPUs are
# H100 NVL). Same torch release, same kernels' source. Only the inference subset of the
# ~400-line requirements.txt is installed (no deepspeed / wandb / jupyter / spacy / SAT).
# `itk` is deliberately NOT installed (it is not in the authors' requirements either), so
# MONAI's LoadImage resolves .nii.gz to NibabelReader exactly as in the authors' env.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

echo "[setup_env] uv: $UV ($("$UV" --version))"
echo "[setup_env] python 3.9.23 (authors' wandb run 2025-06-28: python 3.9.23)"
"$UV" python install --no-bin 3.9.23

if [ ! -x "$PY" ]; then
  echo "[setup_env] creating venv $ENV_DIR"
  "$UV" venv --no-project --no-config --python 3.9.23 "$ENV_DIR"
else
  echo "[setup_env] venv exists: $ENV_DIR"
fi

echo "[setup_env] installing pinned packages"
"$UV" pip install --no-config --python "$PY" \
  --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu118 \
  --index-strategy unsafe-best-match \
  "torch==2.0.1+cu118" "torchvision==0.15.2+cu118" "triton==2.0.0" \
  "transformers==4.28.1" "tokenizers==0.13.3" "sentencepiece==0.1.99" \
  "peft==0.7.1" "accelerate==0.25.0" "safetensors==0.4.1" "huggingface-hub==0.24.6" \
  "monai==1.3.0" "nibabel==5.1.0" "numpy==1.26.3" "scipy==1.10.1" \
  "einops==0.8.0" "einops-exts==0.0.4" "pandas==2.0.3" "tqdm==4.66.5" \
  "Pillow==9.4.0" "protobuf==4.25.1" "psutil==5.9.7" "PyYAML==6.0.1" \
  "regex==2023.12.25" "requests==2.32.2" "filelock==3.13.1" "typing_extensions==4.9.0" \
  "sympy==1.12" "mpmath==1.3.0" "networkx==3.2.1" "Jinja2==3.1.2" "MarkupSafe==2.1.3" \
  "cmake==3.28.1" "lit==17.0.6" "packaging==22.0" "python-dateutil==2.8.2" "pytz==2023.3" \
  "tzdata==2023.4" "six==1.16.0"
# (certifi / idna / urllib3 / charset-normalizer / fsspec float: TLS/HTTP stack only.)

echo "[setup_env] official repo -> $CLONE @ $REG2RG_COMMIT"
if [ ! -d "$CLONE/.git" ]; then
  git clone --quiet "$REG2RG_REPO" "$CLONE"
fi
if [ "$(git -C "$CLONE" rev-parse HEAD)" != "$REG2RG_COMMIT" ]; then
  git -C "$CLONE" fetch --quiet origin
  git -C "$CLONE" checkout --quiet --detach "$REG2RG_COMMIT"
fi
test "$(git -C "$CLONE" rev-parse HEAD)" = "$REG2RG_COMMIT"
if [ -n "$(git -C "$CLONE" status --porcelain --untracked-files=no)" ]; then
  echo "[setup_env] ERROR: $CLONE has local modifications; the runner imports it verbatim." >&2
  git -C "$CLONE" status --short >&2
  exit 1
fi

echo "[setup_env] import check"
"$PY" - "$CLONE" <<'EOF'
import sys, importlib
clone = sys.argv[1]
import torch, torchvision, transformers, tokenizers, sentencepiece, peft, accelerate, monai, nibabel
import numpy, scipy, einops, einops_exts, huggingface_hub, safetensors, pandas
print("python", sys.version.split()[0])
for m in (torch, torchvision, transformers, tokenizers, peft, accelerate, monai, nibabel, numpy,
          scipy, einops, huggingface_hub, safetensors, pandas, sentencepiece):
    print(f"  {m.__name__:16s} {getattr(m, '__version__', '?')}")
print("  torch.version.cuda", torch.version.cuda, "| compiled arch list", torch.cuda.get_arch_list()
      if torch.cuda.is_available() else "(no CUDA visible here)")
sys.path.insert(0, clone + "/src")
importlib.import_module("Model.Reg2RG")
importlib.import_module("Dataset.radgenome_dataset_test")
print("  official modules Model.Reg2RG / Dataset.radgenome_dataset_test import OK")
EOF
echo "[setup_env] done: $ENV_DIR"
