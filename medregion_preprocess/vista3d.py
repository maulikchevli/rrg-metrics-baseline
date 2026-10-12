"""VISTA-3D multilabel mask consumer.

VISTA-3D (https://huggingface.co/MONAI/vista3d) outputs a single ``uint8``
NIfTI per scan where each voxel's value is a class id in 0..127. We do NOT
run VISTA-3D here; the masks are assumed to have been produced upstream (per
``project_medregion_arm1``: ``/workspace/data/ct_rate/vista_multilabels/`` for
CT-RATE train; validation set still needs to be generated).

This module owns:
- ``load_vista_labels``: parse the canonical label id->name map (bundled with
  VISTA-3D under ``docs/labels.json``, or provided as a plain dict).
- ``load_scan_mask``: load a single scan's mask into memory.
- ``resolve_mask_path``: map a scan id (e.g. ``train_4235_a_1``) to the file
  on disk, following the ``{scan_id}_trans.nii.gz`` convention.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import yaml


DEFAULT_LABELS_PATH = Path(
    "/workspace/data/hf_cache/hub/models--MONAI--vista3d/snapshots/"
    "c6dbe159632a4767696e09f91d74d729b82e73e6/docs/labels.json"
)


def load_vista_labels(path: str | Path | None = None) -> dict[str, int]:
    """Return ``{label_name: id}`` from VISTA-3D's canonical labels file."""
    p = Path(path) if path else DEFAULT_LABELS_PATH
    with open(p) as f:
        return json.load(f)


def resolve_mask_path(root: str | Path, scan_id: str) -> Path:
    """Map ``train_4235_a_1`` -> ``<root>/train_4235_a_1/train_4235_a_1_trans.nii.gz``.

    ``root`` is the split subdir (e.g. ``.../vista_multilabels/ct_rate_train``).
    """
    root = Path(root)
    return root / scan_id / f"{scan_id}_trans.nii.gz"


def load_scan_mask(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a VISTA multilabel mask. Returns ``(data, affine)``.

    Data is returned as ``uint8`` (VISTA's native dtype); shape is ``(X, Y, Z)``.
    """
    im = nib.load(str(path))
    data = np.asarray(im.dataobj, dtype=np.uint8)
    return data, im.affine


def load_label_mapping(config_path: str | Path) -> dict[str, Any]:
    """Load our ``configs/medregion/vista3d_labels.yaml`` schema.

    Returns the raw dict with keys ``regions``, ``side_regions``,
    ``pathology_labels``. The trainer/preprocessing modules pick what they need.
    """
    with open(config_path) as f:
        return yaml.safe_load(f)
