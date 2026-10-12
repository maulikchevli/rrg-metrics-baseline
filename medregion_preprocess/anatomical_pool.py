"""Shared helpers for anatomy-anchored pooling of COLIPRI patch tokens.

Two consumers:
  * scripts/extract_anatomical_pooled_embeddings.py -- computes the (K, 13824)
    weights matrix and immediately collapses it into (K, 768) pooled tokens.
  * image_route/scripts/extract_anatomical_token_labels.py -- persists the (K, 13824)
    weights so downstream MedARC-style pool functions can access token-level
    membership at training time.

Constants and helpers are the shared source of truth for token/patch geometry
and the mask-to-weight computation, so the two extractors cannot drift.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torchio as tio
import yaml

from colipri_preprocess.transforms import (
    DEFAULT_INPUT_SIZE,
    DEFAULT_ORIENTATION,
    DEFAULT_SPACING,
)


# COLIPRI @ 192^3 with patch size 8 -> 24^3 token grid = 13824 patches.
PATCH_GRID: int = 24
PATCH_SIZE: int = DEFAULT_INPUT_SIZE // PATCH_GRID     # 8
N_PATCHES: int = PATCH_GRID ** 3                        # 13824

# VISTA-3D masks live under these two roots on this box.
MASK_ROOTS: dict[str, str] = {
    "train": "/workspace/data/ct_rate/vista_multilabels/ct_rate_train",
    "validation": "/workspace/data/ct_rate/vista_multilabels/ct_rate_val",
}


def build_mask_transform() -> tio.Compose:
    """Label-safe variant of the COLIPRI CT transform.

    Same reorient (RAS) + resample (2 mm iso, nearest for labels via LabelMap)
    + centre crop/pad (192^3) as the CT-side transform. LabelMap tells torchio
    to use nearest interpolation for the resample, and CropOrPad pads with 0
    (background label) instead of the CT-side 'minimum' policy.
    """
    return tio.Compose([
        tio.ToOrientation(orientation=DEFAULT_ORIENTATION),
        tio.Resample(
            target=DEFAULT_SPACING,
            image_interpolation="linear",
            label_interpolation="nearest",
            antialias=False,
        ),
        tio.CropOrPad(
            target_shape=(DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE),
            padding_mode=0,
        ),
    ])


def load_slot_table(labels_yaml: Path) -> tuple[list[str], list[list[int]]]:
    """Read the anatomical slot table (slot -> VISTA label ids).

    Returns parallel lists (names, ids). Asserts slot ids are dense 0..K-1 and
    the num_slots field matches the row count, so a truncated / mis-edited
    labels YAML fails loud rather than pooling a silently-wrong subset.
    """
    with open(labels_yaml) as f:
        cfg = yaml.safe_load(f)
    slots = sorted(cfg["slots"], key=lambda s: int(s["slot"]))
    assert [s["slot"] for s in slots] == list(range(len(slots))), \
        f"slot ids must be dense 0..{len(slots)-1}, got {[s['slot'] for s in slots]}"
    names = [s["name"] for s in slots]
    ids = [list(s["ids"]) for s in slots]
    assert cfg.get("num_slots", len(slots)) == len(slots), \
        f"num_slots={cfg.get('num_slots')} != len(slots)={len(slots)}"
    return names, ids


def list_empty_ids_slots(labels_yaml: Path) -> list[int]:
    """Return the slot indices whose ids list is empty (`ids: []`).

    Empty-ids slots are the sentinel for "compute from the whole volume rather
    than a VISTA mask" -- historically the global_mean / global_attn slots. The
    sidecar extractor writes an all-zero weights row for these; downstream pool
    functions dispatch by slot NAME (see classify_empty_ids_slots).
    """
    _, ids = load_slot_table(labels_yaml)
    return [k for k, id_list in enumerate(ids) if not id_list]


def classify_empty_ids_slots(labels_yaml: Path) -> dict[int, str]:
    """Return {slot_index: op_name} for each empty-ids slot.

    Op names, matched by slot name:
      * "mean" -- arithmetic mean over the whole 13824-patch volume (matches
                  the current Anat-63 arm's global_mean token)
      * "attn" -- COLIPRI's own pretrained AttentionPool1D over the whole
                  volume (matches Anat-63 global_attn)
      * "medarc_whole" -- fallback: run MedARC select+merge / weighted-mean on
                  the whole volume. Reserved for any future empty-ids slots.

    The sidecar cache is agnostic to which op an empty-ids slot uses; the pool
    functions dispatch at forward time.
    """
    names, ids = load_slot_table(labels_yaml)
    ops: dict[int, str] = {}
    for k, (name, id_list) in enumerate(zip(names, ids)):
        if id_list:
            continue
        if name == "global_mean":
            ops[k] = "mean"
        elif name == "global_attn":
            ops[k] = "attn"
        else:
            ops[k] = "medarc_whole"
    return ops


def mask_to_patch_weights(
    mask_192: np.ndarray, slot_ids: list[list[int]],
) -> np.ndarray:
    """Downsample a 192^3 uint8 label map to per-slot per-patch occupancy.

    mask_192: (192, 192, 192) uint8 label map in RAS + 2mm-iso + crop/pad space
    (post-`build_mask_transform`).

    Returns: (K, 13824) float32 -- fractional occupancy of slot k in patch p.
    Patches are raster-scanned in numpy C-order over the (24, 24, 24) view of
    the axis-0 tensor -- the SAME order the encoder emits tokens in. Slots
    with empty ids (global tokens, e.g. mean_pool / attn_pool) get an all-zero
    row and must be filled by callers post-hoc.
    """
    if mask_192.shape != (DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE, DEFAULT_INPUT_SIZE):
        raise ValueError(f"expected mask shape (192,192,192), got {mask_192.shape}")

    K = len(slot_ids)
    weights = np.zeros((K, N_PATCHES), dtype=np.float32)

    m = mask_192.reshape(
        PATCH_GRID, PATCH_SIZE,
        PATCH_GRID, PATCH_SIZE,
        PATCH_GRID, PATCH_SIZE,
    )

    for k, ids in enumerate(slot_ids):
        if not ids:
            # global slot -- stays all-zero; caller fills or ignores.
            continue
        if len(ids) == 1:
            member = (m == ids[0])
        else:
            member = np.isin(m, ids)
        occ = member.astype(np.float32).mean(axis=(1, 3, 5))  # (24, 24, 24)
        weights[k] = occ.reshape(-1)
    return weights
