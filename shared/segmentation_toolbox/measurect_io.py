#!/usr/bin/env python3
"""Shared I/O + label-map contracts for the MeasureCT geometry pipeline.

This module is the single place that knows
  * where TotalSegmentator writes each mask (filename per ROI), and
  * how to load a mask / CT into ``(array, spacing, roles)`` for the geometry
    engine (spacing aligned to the array axes, anatomical orientation from the
    affine).

Every downstream script (the TotalSegmentator runner, the geometry driver, the
go/no-go, the nodule A/B) imports these constants so the mask-directory layout
is defined exactly once.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import nibabel as nib
except Exception:  # pragma: no cover
    nib = None

from geometry.orientation import AxisRoles, roles_from_affine


# --------------------------------------------------------------------------- #
# TotalSegmentator output contract
# --------------------------------------------------------------------------- #
# TotalSegmentator (default, multi-file) writes one <roi>.nii.gz per label into
# an output directory per input volume.  These are the ROIs the go/no-go needs.
# `task` is the TS subtask that produces the file (we run `-ta <task>`).
# great vessels TS v2 `total` actually segments -> centerline inscribed-diameter
# geometry (like the aorta).  NOTE: TS v2 has NO `pulmonary_artery` class (only
# `pulmonary_vein`); the main PA (sized in 5.9% of GT) needs a different source
# (VISTA3D / a cardiac subtask) — do NOT put pulmonary_artery here or the run
# KeyErrors.  All names below are verified against the installed TS class_map.
VESSELS = ["aorta", "brachiocephalic_trunk",
           "superior_vena_cava", "inferior_vena_cava"]
# abdominal organs TS segments -> host ROIs for focal cyst/lesion detection
ABDOMINAL_ORGANS = ["liver", "spleen", "kidney_left", "kidney_right",
                    "adrenal_gland_left", "adrenal_gland_right", "pancreas",
                    "gallbladder"]
# focal findings TS segments DIRECTLY (native cyst masks — measured without an
# HU cue): the renal cysts.
TS_FOCAL = ["kidney_cyst_left", "kidney_cyst_right"]
LUNG_LOBES = ["lung_upper_lobe_left", "lung_lower_lobe_left",
              "lung_upper_lobe_right", "lung_middle_lobe_right",
              "lung_lower_lobe_right"]
# mediastinal soft-tissue/tubular structures the LYMPH-NODE cue must SUBTRACT so
# they are not mistaken for nodes (heart + the great vessels above already cover
# the rest; bone/air are excluded by HU in the cue).
MEDIASTINAL_REF = ["trachea", "esophagus", "pulmonary_vein",
                   "atrial_appendage_left"]

TS_TASKS = {
    "total": (VESSELS + ["heart", "thyroid_gland"] + LUNG_LOBES
              + ABDOMINAL_ORGANS + TS_FOCAL + MEDIASTINAL_REF),
    "pleural_pericard_effusion": ["pleural_effusion", "pericardial_effusion"],
    "lung_nodules": ["lung_nodules"],
}
# ROI filename (without .nii.gz) -> the geometry finding_type it feeds.
ROI_FILE = {
    "aorta": "aorta",
    "pulmonary_artery": "pulmonary_artery",
    "pleural_effusion": "pleural_effusion",
    "pericardial_effusion": "pericardial_effusion",
    "lung_nodules": "lung_nodules",
    "heart": "heart",
}


def ts_mask_path(mask_dir: str, roi: str) -> str:
    """Path to a single-ROI TotalSegmentator mask file."""
    return os.path.join(mask_dir, f"{roi}.nii.gz")


def has_roi(mask_dir: str, roi: str) -> bool:
    return os.path.isfile(ts_mask_path(mask_dir, roi))


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
@dataclass
class LoadedMask:
    mask: np.ndarray          # boolean, array-order
    spacing: tuple            # mm per axis, aligned to array axes
    roles: AxisRoles          # anatomical axis mapping (from the affine)
    affine: np.ndarray


def load_mask(path: str, label: Optional[int] = None) -> LoadedMask:
    """Load a NIfTI label/mask file as a boolean mask + spacing + anatomical
    roles.  ``label`` selects one integer label (default: any non-zero)."""
    if nib is None:  # pragma: no cover
        raise RuntimeError("nibabel required")
    img = nib.load(str(path))
    arr = np.asarray(img.dataobj)
    mask = (arr == label) if label is not None else (arr != 0)
    spacing = tuple(float(z) for z in img.header.get_zooms()[:3])
    roles = roles_from_affine(img.affine)
    return LoadedMask(mask=mask.astype(bool), spacing=spacing, roles=roles,
                      affine=np.asarray(img.affine))


def load_ct_hu(path: str, clip=(-1024.0, 3071.0), guard: bool = True) -> np.ndarray:
    """Load a CT volume as HU, aligned to the same array order as ``load_mask``.

    CT-RATE stores RescaleSlope/Intercept; nibabel's ``get_fdata`` applies them.
    The known CT-RATE double-rescale trap is *re-applying* slope/intercept to
    data that was already rescaled on disk — we do not re-apply anything here
    (``get_fdata`` handles it once).  ``guard`` warns when the median HU is
    implausible (a sign the volume was double-rescaled upstream)."""
    if nib is None:  # pragma: no cover
        raise RuntimeError("nibabel required")
    img = nib.load(str(path))
    hu = np.asarray(img.get_fdata(dtype=np.float32))
    if guard:
        med = float(np.median(hu))
        if med < -1100 or med > 500:
            import warnings
            warnings.warn(f"{os.path.basename(path)}: implausible median HU "
                          f"{med:.0f} — check for double rescale / wrong units")
    if clip is not None:
        hu = np.clip(hu, clip[0], clip[1])
    return hu


__all__ = ["TS_TASKS", "ROI_FILE", "LUNG_LOBES", "ts_mask_path", "has_roi",
           "LoadedMask", "load_mask", "load_ct_hu"]
