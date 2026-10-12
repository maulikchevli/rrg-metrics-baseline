#!/usr/bin/env bash
# Idempotent env build for the MedGemma 1.5 4B CT-RATE baseline.
#   env   : baselines/_work/envs/medgemma15_4b   (uv venv, python 3.12, exact pins)
#   clone : baselines/_work/third_party/medgemma15_4b @ $OFFICIAL_COMMIT
# Re-running is safe: an existing venv / clone is reused and re-pinned.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
UV="${UV:-$(command -v uv || echo uv)}"
[ -x "$UV" ] || { echo "[setup_env] uv not found (set UV=/path/to/uv)" >&2; exit 1; }
PY_VERSION=3.12

echo "[setup_env] official clone -> $CLONE @ $OFFICIAL_COMMIT"
mkdir -p "$(dirname "$CLONE")"
if [ ! -d "$CLONE/.git" ]; then
  git clone --quiet "$OFFICIAL_REPO_URL" "$CLONE"
fi
if [ "$(git -C "$CLONE" rev-parse HEAD)" != "$OFFICIAL_COMMIT" ]; then
  git -C "$CLONE" cat-file -e "$OFFICIAL_COMMIT^{commit}" 2>/dev/null || git -C "$CLONE" fetch --quiet origin
  git -C "$CLONE" checkout --quiet --detach "$OFFICIAL_COMMIT"
fi
[ "$(git -C "$CLONE" rev-parse HEAD)" = "$OFFICIAL_COMMIT" ] || { echo "[setup_env] clone not at pinned commit" >&2; exit 1; }
[ -f "$CLONE/notebooks/high_dimensional_ct_hugging_face.ipynb" ] || { echo "[setup_env] CT notebook missing in clone" >&2; exit 1; }

if [ ! -x "$PY" ]; then
  echo "[setup_env] creating venv $ENV_DIR (uv-managed python $PY_VERSION)"
  "$UV" venv --quiet --python "$PY_VERSION" --python-preference only-managed "$ENV_DIR"
else
  echo "[setup_env] venv exists: $ENV_DIR"
fi

echo "[setup_env] torch/torchvision (cu128 index)"
"$UV" pip install --quiet --python "$PY" --index-url https://download.pytorch.org/whl/cu128 \
  "torch==2.8.0+cu128" "torchvision==0.23.0+cu128"
echo "[setup_env] pinned requirements"
"$UV" pip install --quiet --python "$PY" -r "$ARM_DIR/requirements.txt"
"$UV" pip freeze --python "$PY" > "$ARM_DIR/requirements.lock.txt"

"$PY" -I - <<'PY' | tee "$ARM_DIR/setup_env.versions.txt"
import platform, PIL, PIL.features, numpy, torch, torchvision, transformers, accelerate, huggingface_hub
import tokenizers, safetensors, nibabel, pydicom, jinja2
from transformers import AutoProcessor, AutoModelForImageTextToText, Gemma3ForConditionalGeneration  # noqa: F401
assert PIL.features.check("jpg"), "Pillow built without JPEG support"
print("python", platform.python_version(), "| torch", torch.__version__, "cuda", torch.version.cuda,
      "| torchvision", torchvision.__version__, "| transformers", transformers.__version__,
      "| accelerate", accelerate.__version__, "| huggingface_hub", huggingface_hub.__version__,
      "| tokenizers", tokenizers.__version__, "| safetensors", safetensors.__version__,
      "| numpy", numpy.__version__, "| pillow", PIL.__version__,
      "(libjpeg-turbo", PIL.features.version("libjpeg_turbo"), ")",
      "| nibabel", nibabel.__version__, "| pydicom", pydicom.__version__, "| jinja2", jinja2.__version__)
PY
echo "[setup_env] OK (env $ENV_DIR, clone $(git -C "$CLONE" rev-parse --short HEAD))"
