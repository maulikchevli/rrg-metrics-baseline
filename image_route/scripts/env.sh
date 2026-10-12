# Common cache/env locations for vlm_rrg. Source before every uv run.
#
#   source "$(dirname "$0")/env.sh"
#
# All caches under /workspace/data/ so we don't fill up /home or /workspace/users
# quota. HF_HOME sets the root; HF_HUB_CACHE / TRANSFORMERS_CACHE / etc. all
# derive from it, so setting one variable propagates to all HF libraries
# (huggingface_hub, transformers, datasets, accelerate, tokenizers).

# Unconditional export -- overrides whatever is in the calling shell so all
# repo scripts land in the shared /workspace/data/cache/ location regardless of ~/.bashrc.
export HF_HOME=/workspace/data/hf_cache
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export HF_DATASETS_CACHE="$HF_HOME/datasets"

# torch.hub cache
export TORCH_HOME=/workspace/data/cache/torch_cache

# Reduce fragmentation OOMs on long sequences (8000 visual tokens through a 32B LLM
# leaves ~4GB unallocated-but-reserved on a 94GB H100; expandable_segments lets that
# be reclaimed for large allocations). See pytorch docs.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Idempotent create. Silent-fail if the mount is read-only or missing --
# the follow-up sanity check will explain why.
mkdir -p "$HF_HOME" "$HF_HUB_CACHE" "$TORCH_HOME" 2>/dev/null || true

if [ "${VLM_RRG_ENV_QUIET:-0}" != "1" ]; then
    # Show both the value AND the resolved path -- if HF_HOME turned out to be
    # a symlink to somewhere else, we want to know.
    HF_HOME_REAL="$(readlink -f "$HF_HOME" 2>/dev/null || echo "$HF_HOME")"
    echo "[env] HF_HOME    = $HF_HOME  (real: $HF_HOME_REAL)"
    echo "[env] TORCH_HOME = $TORCH_HOME"
    if [ ! -w "$HF_HOME" ]; then
        echo "[env] WARNING: HF_HOME is NOT writable by $(whoami). Check /workspace/data/hf_cache perms."
    fi
fi
