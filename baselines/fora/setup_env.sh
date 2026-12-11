#!/usr/bin/env bash
# Idempotent build of the two FORA envs (needs pypi.org, download.pytorch.org; no GPU):
#   bash baselines/fora/setup_env.sh           build / verify both envs
#   bash baselines/fora/setup_env.sh --check   exit 0 iff both envs match their locks and import
# 1) pinned clones (FORA, DINOv3, CADS) must be at the commits in env.sh, unmodified
# 2) _work/envs/fora      python 3.12: the versions of the paper outputs (inference/README.md "Software": torch
#    2.12.0+cu130, transformers 5.8.0, peft 0.19.1, numpy 2.4.6) + scipy, h5py, nibabel, pillow, pydicom, torchvision
# 3) _work/envs/fora_cads python 3.11: torch 2.5.1+cu124 (CADS README example) + CADS -e (nnunetv2 2.5.2; TPTBox 0.3.0
#    pins numpy < 2, so CADS cannot share the FORA env). FORA calls CADS as an external command anyway.
# First build resolves requirements*.in and writes the *.lock.txt files; later builds install exactly the locks.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
LOCK="$FORA_HERE/requirements.lock.txt"
CLOCK="$FORA_HERE/requirements_cads.lock.txt"

clone_ok() {  # dir commit
  [ -d "$1/.git" ] && [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] && git -C "$1" diff --quiet HEAD --
}
imports_ok() {
  "$PY" - <<'EOF'
import torch, torchvision, transformers, peft, numpy, scipy, h5py, nibabel, PIL, pydicom
from transformers import AutoModelForImageTextToText
assert torch.__version__.startswith("2.12.0") and transformers.__version__ == "5.8.0" and peft.__version__ == "0.19.1"
import dinov3.layers, fora.encoder.model, fora.mil.bag, fora.reportgen.decoding.generator, fora.reportgen.writer.dino_stream
import ct_inputs, ct_pipeline
print("fora env: torch", torch.__version__, "cuda", torch.version.cuda, "| torchvision", torchvision.__version__,
      "| transformers", transformers.__version__, "| peft", peft.__version__, "| numpy", numpy.__version__)
EOF
  "$CADS_PY" - <<'EOF'
import torch, nnunetv2, numpy, cads.utils.inference, cads.utils.libs
print("cads env: torch", torch.__version__, "cuda", torch.version.cuda, "| numpy", numpy.__version__)
EOF
}
check() {
  clone_ok "$FORA_REPO" "$FORA_COMMIT" && clone_ok "$DINOV3_REPO" "$DINOV3_COMMIT" && clone_ok "$CADS_REPO" "$CADS_COMMIT" \
    && [ -f "$ENV_DIR/.lock_sha" ] && [ "$(sha256sum "$LOCK" | cut -d' ' -f1)" = "$(cat "$ENV_DIR/.lock_sha")" ] \
    && [ -f "$CADS_ENV/.lock_sha" ] && [ "$(sha256sum "$CLOCK" | cut -d' ' -f1)" = "$(cat "$CADS_ENV/.lock_sha")" ] \
    && imports_ok
}
if [ "${1:-}" = "--check" ]; then check; exit $?; fi
if check 2>/dev/null; then echo "envs ok: $ENV_DIR $CADS_ENV"; exit 0; fi

for spec in "$FORA_REPO|$FORA_COMMIT|https://github.com/forithmus/FORA.git" \
            "$DINOV3_REPO|$DINOV3_COMMIT|https://github.com/facebookresearch/dinov3.git" \
            "$CADS_REPO|$CADS_COMMIT|https://github.com/murong-xu/CADS.git"; do
  IFS='|' read -r dir commit url <<<"$spec"
  if [ ! -d "$dir/.git" ]; then
    rm -rf "$dir.partial"; git init -q "$dir.partial"; git -C "$dir.partial" remote add origin "$url"
    git -C "$dir.partial" fetch -q --depth 1 origin "$commit"
    git -C "$dir.partial" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD; mv "$dir.partial" "$dir"
  fi
  clone_ok "$dir" "$commit" || { echo "ERROR: $dir is not at $commit or was modified" >&2; exit 1; }
done

build() {  # env_dir python requirements.in lock torch_index [extra install args...]
  local env=$1 pyver=$2 req=$3 lock=$4 index=$5; shift 5
  [ -x "$env/bin/python" ] || "$UV" venv --python "$pyver" "$env"
  if [ -f "$lock" ]; then
    "$UV" pip install --python "$env/bin/python" --index-url https://pypi.org/simple --extra-index-url "$index" \
      --index-strategy unsafe-best-match -r "$lock" "$@"
  else
    "$UV" pip install --python "$env/bin/python" --index-url https://pypi.org/simple --extra-index-url "$index" \
      --index-strategy unsafe-best-match -r "$req" "$@"
    "$UV" pip freeze --python "$env/bin/python" | grep -v -E '^(-e |cads|CADS)' > "$lock.tmp" && mv "$lock.tmp" "$lock"
  fi
  sha256sum "$lock" | cut -d' ' -f1 > "$env/.lock_sha"
}
build "$ENV_DIR" 3.12 "$FORA_HERE/requirements.in" "$LOCK" https://download.pytorch.org/whl/cu130
build "$CADS_ENV" 3.11 "$FORA_HERE/requirements_cads.in" "$CLOCK" https://download.pytorch.org/whl/cu124
"$UV" pip install --python "$CADS_PY" --no-deps -e "$CADS_REPO"
imports_ok
echo "envs ok: $ENV_DIR $CADS_ENV"
