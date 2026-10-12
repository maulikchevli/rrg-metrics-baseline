#!/usr/bin/env bash
# Idempotent env build for the ClinFusion-8B CT-RATE runner (arm: clinfusion_8b).
#   bash setup_env.sh           # create / repair (no-op when complete)
#   FORCE=1 bash setup_env.sh   # wipe the venv and rebuild it (locks + clone are kept)
# Network: github.com (+ its release-asset CDN) for the clone and the flash-attn wheel,
#          pypi.org + files.pythonhosted.org for packages, uv's python download mirror.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
log() { echo "[setup $(date +%H:%M:%S)] $*"; }

PY_VERSION=3.11.13          # official: python 3.11 (install_from_scratch.sh `uv venv --python 3.11`)
RELEASE_DATE=2026-07-27T00:00:00Z   # official code release (commit f0555b0) -> resolve unpinned deps as of then
FA_WHL="flash_attn-2.8.3+cu128torch2.8-cp311-cp311-linux_x86_64.whl"   # exact filename in official requirements.txt
FA_URL="https://github.com/mjun0812/flash-attention-prebuild-wheels/releases/download/v0.7.16/flash_attn-2.8.3%2Bcu128torch2.8-cp311-cp311-linux_x86_64.whl"
FA_SHA256=3139fa0a11a517057336890376a00ae55ab6e87278c02a68387c24626e597bd9

# 1. official repo at the pinned commit -----------------------------------------------------
log "1/6 official repo -> $REPO @ $REPO_COMMIT"
mkdir -p "$(dirname "$REPO")"
if [ ! -d "$REPO/.git" ]; then
  # LFS smudge skipped: the only LFS object is the 2D/text eval jsonl (not used here).
  GIT_LFS_SKIP_SMUDGE=1 git clone --quiet "$REPO_URL" "$REPO"
fi
if [ "$(git -C "$REPO" -c safe.directory='*' rev-parse HEAD)" != "$REPO_COMMIT" ]; then
  GIT_LFS_SKIP_SMUDGE=1 git -C "$REPO" -c safe.directory='*' fetch --quiet origin "$REPO_COMMIT" || true
  GIT_LFS_SKIP_SMUDGE=1 git -C "$REPO" -c safe.directory='*' checkout --quiet "$REPO_COMMIT"
fi
test "$(git -C "$REPO" -c safe.directory='*' rev-parse HEAD)" = "$REPO_COMMIT"
test -f "$REPO/custom_model/medevalkit_adapter_qwen3_vl.py"
test -f "$REPO/eval/Evaluation/datasets/3d_eval_data_ct-rate_amos_3d-rad.jsonl"
if [ -n "$(git -C "$REPO" -c safe.directory='*' status --porcelain --untracked-files=no)" ]; then
  echo "ERROR: tracked files in $REPO were modified; refusing to run on a dirty official clone." >&2
  git -C "$REPO" -c safe.directory='*' status --short --untracked-files=no >&2; exit 1
fi

# 2. flash-attn prebuilt wheel (README: place it in the project root) -------------------------
log "2/6 flash-attn wheel"
if [ ! -f "$REPO/$FA_WHL" ] || ! echo "$FA_SHA256  $REPO/$FA_WHL" | sha256sum -c --status; then
  curl -sSL --retry 3 -o "$REPO/$FA_WHL.part" "$FA_URL"
  echo "$FA_SHA256  $REPO/$FA_WHL.part" | sha256sum -c --status || { echo "ERROR: flash-attn wheel sha256 mismatch" >&2; exit 1; }
  mv "$REPO/$FA_WHL.part" "$REPO/$FA_WHL"
fi

# 3. lock files (committed next to this script; only (re)generated when missing) -------------
log "3/6 lock files"
if [ ! -f "$ARM_DIR/official.lock.txt" ]; then
  grep -v '^flash_attn' "$REPO/requirements.txt" > "$TMPDIR/official_req_nowheel.txt"
  "$UV" pip compile "$TMPDIR/official_req_nowheel.txt" --python-version 3.11 \
      --python-platform x86_64-manylinux_2_28 --index-url https://pypi.org/simple \
      --exclude-newer "$RELEASE_DATE" --no-header -o "$ARM_DIR/official.lock.txt"
fi
if [ ! -f "$ARM_DIR/requirements.lock.txt" ]; then
  "$UV" pip compile "$ARM_DIR/requirements.in" -c "$ARM_DIR/official.lock.txt" --python-version 3.11 \
      --python-platform x86_64-manylinux_2_28 --index-url https://pypi.org/simple \
      --exclude-newer "$RELEASE_DATE" --no-header -o "$ARM_DIR/requirements.lock.txt"
fi

# 4. venv ------------------------------------------------------------------------------------
if [ "${FORCE:-0}" = "1" ] && [ -d "$ENV_DIR" ]; then log "FORCE=1 -> removing $ENV_DIR"; rm -rf "$ENV_DIR"; fi
log "4/6 venv (python $PY_VERSION) -> $ENV_DIR"
if [ ! -x "$PY" ]; then
  "$UV" python install --no-bin "$PY_VERSION"
  "$UV" venv --quiet --python "$PY_VERSION" "$ENV_DIR"
fi

# 5. packages --------------------------------------------------------------------------------
log "5/6 packages"
# deepspeed ships only an sdist whose setup.py imports torch -> install it after torch, without
# build isolation (DS_BUILD_OPS=0: no CUDA op pre-compilation; it is only imported).
grep -v -E '^deepspeed==' "$ARM_DIR/requirements.lock.txt" > "$TMPDIR/lock_nods.txt"
"$UV" pip install --quiet --python "$PY" --index-url https://pypi.org/simple -r "$TMPDIR/lock_nods.txt"
DS_PIN=$(grep -E '^deepspeed==' "$ARM_DIR/requirements.lock.txt")
if ! "$PY" -c "import importlib.metadata as m,sys; sys.exit(m.version('deepspeed')!='${DS_PIN#deepspeed==}')" 2>/dev/null; then
  "$UV" pip install --quiet --python "$PY" --index-url https://pypi.org/simple --no-build-isolation --no-deps "$DS_PIN"
fi
if ! "$PY" -c "import importlib.metadata as m,sys; sys.exit(m.version('flash_attn')!='2.8.3')" 2>/dev/null; then
  "$UV" pip install --quiet --python "$PY" --no-deps "$REPO/$FA_WHL"
fi
# the env must match the lock exactly (no stray / missing packages)
"$UV" pip sync --quiet --dry-run --python "$PY" "$ARM_DIR/requirements.lock.txt" 2>&1 | grep -E '^ ?[-+~]' | grep -v -E 'flash-attn' && \
  { echo "WARN: env differs from requirements.lock.txt (see above)" >&2; } || true

# 6. import check + versions ---------------------------------------------------------------
log "6/6 import check"
cd "$REPO"   # official code is imported as the `custom_model` package from the repo root
"$PY" - <<'EOF' 2>&1 | grep -v -E "Can't initialize NVML|warnings.warn|real_accelerator.py" | tee "$ENV_DIR/VERSIONS.txt"
import importlib.metadata as m, sys, platform
import torch, torchvision, transformers, monai, nibabel, scipy, numpy, open_clip, timm, deepspeed  # noqa
import flash_attn  # noqa: wheel import (CUDA kernels load lazily on first call)
from custom_model.medevalkit_adapter_qwen3_vl import MedEvalKitAdapter, _ct_preprocessing_flexible  # noqa
from custom_model.medical_image_preprocessing import sample_slices_from_volume_to_pil_fast  # noqa
from eval.InferenceEngine.models.utils import read_nifti, nifti_resize  # noqa
pk = ["torch", "torchvision", "transformers", "tokenizers", "accelerate", "monai", "nibabel", "scipy",
      "numpy", "open_clip_torch", "timm", "pillow", "deepspeed", "flash_attn", "huggingface_hub", "safetensors"]
print("python", platform.python_version(), "|", " | ".join(f"{p} {m.version(p)}" for p in pk))
print("torch cuda build", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
assert torch.__version__.startswith("2.8.0") and torch.version.cuda.startswith("12.8"), torch.__version__
assert transformers.__version__ == "4.57.0", transformers.__version__
print("IMPORT_OK")
EOF
grep -q IMPORT_OK "$ENV_DIR/VERSIONS.txt"
git -C "$REPO" -c safe.directory='*' rev-parse HEAD | sed 's/^/clinfusion_commit /' >> "$ENV_DIR/VERSIONS.txt"
log "done: $ENV_DIR"
