"""Custom attention-implementation registration for models whose upstream
support in transformers is incomplete.

Motivation (2026-09-07):
    Qwen3.5-2B-Base has a hybrid attention architecture (20 linear-attention
    layers + 4 full-softmax-attention layers). Only the 4 full layers dispatch
    through `ALL_ATTENTION_FUNCTIONS`. At our target sequence length of
    ~14,464 tokens (13,824 vision + up to ~640 text) the full-attn layers,
    when routed through SDPA, silently fall back to the MATH backend and
    materialise a 13.4 GB N*N score matrix per layer, OOM-ing on 100 GB H100.

    The reason SDPA falls back is `sdpa_attention.py:124` — `is_causal` is
    forced False whenever a padding mask is present, and the resulting full
    mask doesn't satisfy FLASH / EFFICIENT / CUDNN input constraints.

    `attn_implementation="flex_attention"` would work, but transformers 5.16.1
    hardcodes a per-model allowlist at `modeling_utils.py:1951` that Qwen3.5
    isn't on (see transformers issue #34809). Setting that string triggers
    `_flex_attn_can_dispatch` and raises `ValueError`.

    Solution: register the same underlying flex_attention functions under a
    NAME THAT DOES NOT CONTAIN THE SUBSTRING "flex_attention". This
    sidesteps the substring check without any monkey-patching of upstream.

    Two registrations are required — one for the attention forward, one for
    the mask builder. Missing the mask registration was flagged by the
    Sep-7 audit; without it, `_preprocess_mask_arguments` at
    `masking_utils.py:819` early-exits with `attention_mask=None` (silent
    correctness bug at batch > 1) or KeyErrors at line 943.

Usage:
    # In train.py / infer.py, BEFORE `AutoModelForCausalLM.from_pretrained(...)`:
    from vlm_rrg.attention_patches import install
    install()

    # In config:
    attn_implementation: vlm_flex
"""
from __future__ import annotations

from transformers.integrations.flex_attention import flex_attention_forward
from transformers.masking_utils import (
    ALL_MASK_ATTENTION_FUNCTIONS,
    flex_attention_mask,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


VLM_FLEX_KEY = "vlm_flex"


def install() -> None:
    """Register `vlm_flex` as an attention implementation. Idempotent."""
    if VLM_FLEX_KEY in ALL_ATTENTION_FUNCTIONS.valid_keys() and \
       VLM_FLEX_KEY in ALL_MASK_ATTENTION_FUNCTIONS._global_mapping:
        return
    ALL_ATTENTION_FUNCTIONS.register(VLM_FLEX_KEY, flex_attention_forward)
    ALL_MASK_ATTENTION_FUNCTIONS.register(VLM_FLEX_KEY, flex_attention_mask)
    print(f"[attention_patches] registered '{VLM_FLEX_KEY}' -> flex_attention_forward "
          f"in ALL_ATTENTION_FUNCTIONS and flex_attention_mask in "
          f"ALL_MASK_ATTENTION_FUNCTIONS", flush=True)
