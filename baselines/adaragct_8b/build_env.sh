#!/usr/bin/env bash
# Idempotent env build for AdaRAG-CT (8B): _work/envs/adaragct_8b (python 3.11, plain `uv venv` + `uv pip install`;
# works with the uv 0.7.13, no --no-bin). First build resolves requirements.in and writes requirements.lock.txt;
# every later build installs exactly the lock. Done marker: <env>/.adaragct_env_ok holding the lock's sha256.
#   bash build_env.sh          (needs pypi.org / files.pythonhosted.org unless every wheel is in _work/uv-cache)
#   bash build_env.sh --check  (exit 0 iff the env matches the lock and imports)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
LOCK="$ARM_DIR/requirements.lock.txt"
MARK="$ENV_DIR/.adaragct_env_ok"

check() {
  [ -x "$PY" ] && [ -f "$LOCK" ] && [ -f "$MARK" ] && [ "$(sha256sum "$LOCK" | cut -d' ' -f1)" = "$(cat "$MARK")" ] \
    && "$PY" -c "import torch, torchvision, transformers, peft, monai, nibabel, scipy, vector_quantize_pytorch, beartype, einops_exts, nltk; from transformers import DynamicCache; assert hasattr(DynamicCache,'from_legacy_cache')" 2>/dev/null
}
if [ "${1:-}" = "--check" ]; then check; exit $?; fi
if check; then echo "env ok: $ENV_DIR"; exit 0; fi

command -v uv >/dev/null || { echo "uv not found" >&2; exit 2; }
[ -x "$PY" ] || uv venv --python 3.11 --seed "$ENV_DIR"
if [ -f "$LOCK" ]; then
  uv pip install --python "$PY" -r "$LOCK"
else
  uv pip install --python "$PY" -r "$ARM_DIR/requirements.in"
  uv pip freeze --python "$PY" | grep -v '^-e ' > "$LOCK.tmp" && mv "$LOCK.tmp" "$LOCK"
fi
"$PY" - <<'EOF'
import torch, transformers, peft, monai, numpy
from transformers import DynamicCache
assert hasattr(DynamicCache, "from_legacy_cache") and hasattr(DynamicCache, "crop")
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__,
      "| peft", peft.__version__, "| monai", monai.__version__, "| numpy", numpy.__version__)
EOF
sha256sum "$LOCK" | cut -d' ' -f1 > "$MARK"
echo "env ok: $ENV_DIR (lock $LOCK)"
