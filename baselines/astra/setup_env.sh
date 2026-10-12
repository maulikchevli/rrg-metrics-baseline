#!/usr/bin/env bash
# Idempotent build of the Astra inference env (CONTRACT.md):
#   bash baselines/astra/setup_env.sh
# 1) official repo zh-Wang-Med/Astra at a pinned commit -> _work/third_party/astra
# 2) uv-managed CPython 3.10 venv                        -> _work/envs/astra
#    (official README, "Environment 2: SFT": `conda create -n astra_sft python=3.10`)
# 3) pinned packages (requirements.txt) with the official requirements_sft_classification.txt
#    as a constraint file, so every transitive dependency gets the official version too
# 4) freeze + import check of the official inference module and the bundled Merlin code
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"

REPO_URL=https://github.com/zh-Wang-Med/Astra.git
REPO_COMMIT=42061d5fe7b7c92a465f123a13f218c194691175
PY_VERSION=3.10.20
TORCH_INDEX=https://download.pytorch.org/whl/cu124
mkdir -p "$WORK/envs" "$WORK/third_party"

# ---- 1) official code at the pinned commit --------------------------------------------
if [ ! -d "$REPO_DIR/.git" ]; then
  tmp="$REPO_DIR.partial"
  rm -rf "$tmp"
  git init -q "$tmp"
  git -C "$tmp" remote add origin "$REPO_URL"
  git -C "$tmp" fetch -q --depth 1 origin "$REPO_COMMIT"
  git -C "$tmp" -c advice.detachedHead=false checkout -q --detach FETCH_HEAD
  mv "$tmp" "$REPO_DIR"
fi
have=$(git -C "$REPO_DIR" rev-parse HEAD)
if [ "$have" != "$REPO_COMMIT" ]; then
  echo "ERROR: $REPO_DIR is at $have, expected $REPO_COMMIT (delete the dir and rerun)" >&2
  exit 1
fi
if ! git -C "$REPO_DIR" diff --quiet HEAD --; then
  echo "ERROR: tracked files in $REPO_DIR were modified; delete the dir and rerun" >&2
  exit 1
fi
echo "official repo: $REPO_DIR @ $have"

# ---- 2) python venv --------------------------------------------------------------------
if [ ! -x "$PY" ]; then
  # --no-bin: do not link python3.10 into ~/.local/bin (read-only / not ours)
  "$UV" python find "$PY_VERSION" >/dev/null 2>&1 || "$UV" python install --no-bin "$PY_VERSION"
  "$UV" venv --no-project --python "$PY_VERSION" "$ENV_DIR"
fi

# ---- 3) packages -----------------------------------------------------------------------
CONSTRAINTS="$WORK/envs/$ARM.official-constraints.txt"
# official env file minus comments, editable installs and the local flash_attn wheel
grep -v -E '^[[:space:]]*(#|-e[[:space:]]|$)|^flash_attn' \
  "$REPO_DIR/requirements_sft_classification.txt" > "$CONSTRAINTS"
"$UV" pip install --python "$PY" \
  --index-url https://pypi.org/simple \
  --extra-index-url "$TORCH_INDEX" \
  --index-strategy unsafe-best-match \
  -r "$ASTRA_HERE/requirements.txt" \
  -c "$CONSTRAINTS"

# ---- 4) freeze + import check ------------------------------------------------------------
"$UV" pip freeze --python "$PY" > "$ASTRA_HERE/env_freeze.txt"
"$PY" - "$REPO_DIR" "$CONSTRAINTS" "$ASTRA_HERE/env_freeze.txt" <<'EOF'
import re, sys
repo, constraints, freeze = sys.argv[1:4]
# every installed package that the official env pins must carry the official version
norm = lambda s: re.sub(r"[-_.]+", "-", s).lower()
official = {}
for line in open(constraints):
    m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
    if m:
        official[norm(m.group(1))] = m.group(2)
bad = []
for line in open(freeze):
    m = re.match(r"^([A-Za-z0-9_.\-]+)==(\S+)", line.strip())
    if m and norm(m.group(1)) in official and official[norm(m.group(1))] != m.group(2):
        bad.append(f"{m.group(1)} {m.group(2)} (official {official[norm(m.group(1))]})")
if bad:
    sys.exit("version mismatch vs official env: " + "; ".join(bad))

sys.path[:0] = [repo, repo + "/Merlin-main"]
import torch, torchvision, transformers, tokenizers, peft, accelerate, monai, nibabel, numpy
import huggingface_hub, safetensors, einops
import infer_one_ct                      # official inference module (module-level imports)
from merlin import Merlin                # bundled Merlin package (imports nltk, ipdb, torchvision)
assert hasattr(infer_one_ct, "load_ct") and hasattr(infer_one_ct, "AstraInference")
print("python", sys.version.split()[0], "| torch", torch.__version__, "(cuda", torch.version.cuda, ")",
      "| torchvision", torchvision.__version__, "| transformers", transformers.__version__,
      "| tokenizers", tokenizers.__version__, "| peft", peft.__version__,
      "| accelerate", accelerate.__version__, "| monai", monai.__version__,
      "| nibabel", nibabel.__version__, "| numpy", numpy.__version__,
      "| hf_hub", huggingface_hub.__version__, "| safetensors", safetensors.__version__)
print("all installed packages that the official env pins match the official versions")
EOF
echo "env ready: $ENV_DIR"
