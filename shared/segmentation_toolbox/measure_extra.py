#!/usr/bin/env python3
"""Thin measurement consumers for the *extra* CT-RATE finding types.

The measurement benchmark already covers aorta (inscribed diameter), pleural /
pericardial effusion (thickness), and lung nodules (long axis) via
``geometry_driver``.  Those three cover ~57 % of the sized GT.  Report
generation needs the FULL measurement vocabulary, so this module adds the thin
geometry consumers for the remaining, mask-backed finding types:

  * great vessels        (pulmonary artery, brachiocephalic trunk, SVC, IVC)
                         -> max inscribed diameter (the validated vessel
                            convention reused from the aorta lane).
  * mediastinal lymph    -> axial SHORT-AXIS diameter (the clinical LN
    nodes                   convention; ">= 1 cm short axis is pathological").
  * mass                 -> RECIST long x short in the max-area axial slice.

WHERE THE MASKS COME FROM (all GPU, all ours; not installed yet):
  * vessels : TotalSegmentator ``-ta total`` writes ``pulmonary_artery.nii.gz``,
              ``brachiocephalic_trunk.nii.gz``, ``superior_vena_cava.nii.gz``,
              ``inferior_vena_cava.nii.gz`` per volume (see run_totalsegmentator).
              The current 50-volume mask set only has aorta/heart/lobes/effusion/
              nodules, so ``measure_vessels`` returns [] until the TS re-run.
  * LN      : Bouget / St.Olavs mediastinal-structures net (see check_bouget.py)
              emits ``mediastinal_lymph_nodes.nii.gz`` — a blob or per-node
              label map.  ``measure_lymph_nodes`` is the ready consumer of that
              file; the Bouget TF1 runtime is not installable in this venv (see
              check_bouget.check_runtime) so the mask is produced separately.
  * mass    : MedSAM2 / other prompt-driven segmentation of the reader-flagged
              mass -> a single-blob mask NIfTI, consumed by ``measure_mass``.

Every row is provenance ``mask-geometry`` and carries a ``mask_ref`` + a
``measure_kind`` naming the convention, so the provenance-gated scorer counts it
on the physics track (see score_provenance).  Geometry is REUSED, never
reimplemented — this file is a consumer, synthetic-validated; the final numbers
must be validated against real GT after the corresponding mask producer is run.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

import measurect_io as mio
from geometry import aorta as G_aorta
from geometry import engine as G
from geometry_driver import _row  # reuse the exact row schema/constructor


# --------------------------------------------------------------------------- #
# vessel finding_type mapping
# --------------------------------------------------------------------------- #
# The pulmonary artery is reported and sized on its own ("main pulmonary artery
# is 42 mm") -> keep its own type.  The brachiocephalic trunk and the venae
# cavae are not sized as distinct GT entities; the GT extractor buckets any
# non-aorta / non-PA vessel size into the generic ``aorta_vessel`` type (which
# score_provenance.canon_type folds to ``aorta``).  So we tag them
# ``aorta_vessel`` to match how the extractor/scorer name vessels.
_VESSEL_FTYPE = {
    "pulmonary_artery": "pulmonary_artery",
    "brachiocephalic_trunk": "aorta_vessel",
    "superior_vena_cava": "aorta_vessel",
    "inferior_vena_cava": "aorta_vessel",
}
# vessels this lane MEASURES if a mask is present, decoupled from the TS
# roi_subset: `pulmonary_artery` is NOT a TS v2 class (it must come from VISTA3D /
# a cardiac subtask), but the lane still measures a pulmonary_artery.nii.gz if one
# appears.  The great veins come from TS `total`.  Aorta is handled by
# geometry_driver.measure_aorta -> excluded here.
_EXTRA_VESSELS = list(_VESSEL_FTYPE)

# minimum lumen a vessel diameter must reach to be emitted (mm) — a floor
# against a spurious 1-2 voxel mask fragment.
_MIN_VESSEL_MM = 5.0
# lymph-node / mass volume floors (mm^3) — drop specks below a clinically
# meaningless size before measuring.
_MIN_LN_MM3 = (np.pi / 6.0) * (3.0 ** 3)      # ~3 mm equivalent-sphere
_MIN_MASS_MM3 = (np.pi / 6.0) * (5.0 ** 3)    # ~5 mm equivalent-sphere


# --------------------------------------------------------------------------- #
# 1) vessels — max inscribed diameter (reuse the aorta convention)
# --------------------------------------------------------------------------- #
def measure_vessels(mask_dir: str, volume: Optional[str] = None,
                    min_diam_mm: float = _MIN_VESSEL_MM) -> list[dict]:
    """One measurement row per great-vessel ROI present in ``mask_dir``.

    Convention = the max inscribed-sphere diameter (2*EDT at the medial ridge),
    the SAME validated vessel convention used for the aorta — reused via
    ``geometry.aorta.inscribed_diameters`` so a tube of lumen D recovers D and
    is robust to centerline-tangent error / arch-style obliquity.  Skips
    ``aorta`` (handled by geometry_driver.measure_aorta).

    ``volume`` defaults to ``basename(mask_dir)`` (the stem == VolumeName).
    Returns [] if none of the vessel masks are present (the current 50-volume
    mask set predates the TS re-run) — this is the ready consumer.
    """
    vol = volume if volume is not None else os.path.basename(os.path.normpath(mask_dir))
    rows: list[dict] = []
    for roi in _EXTRA_VESSELS:
        p = mio.ts_mask_path(mask_dir, roi)
        if not os.path.isfile(p):
            continue
        lm = mio.load_mask(p)
        if not lm.mask.any():
            continue
        _cl, diams = G_aorta.inscribed_diameters(lm.mask, lm.spacing)
        if len(diams) == 0:
            continue
        d = float(diams.max())
        if d < min_diam_mm:
            continue
        rows.append(_row(vol, _VESSEL_FTYPE[roi], d, roi, "max_inscribed"))
    return rows


# --------------------------------------------------------------------------- #
# 2) lymph nodes — axial short-axis diameter (Bouget mask consumer)
# --------------------------------------------------------------------------- #
def measure_lymph_nodes(ln_mask_path: str, volume: Optional[str] = None,
                        spacing_source: Optional[str] = None,
                        min_volume_mm3: float = _MIN_LN_MM3) -> list[dict]:
    """One row per lymph node in a Bouget mediastinal-LN mask.

    The clinical size of a node is its SHORT-AXIS diameter measured in the AXIAL
    plane ("short axis reaching 1 cm"), NOT the 3D minimum — so per node we call
    ``geometry.short_axis(node.submask, spacing, plane_axis=roles.si_axis)``
    (the in-plane min-Feret within the node's max-area axial slice).  The mask
    may be a single blob (all nodes fused) or a per-node label map;
    ``geometry.find`` splits connected nodes either way, and each component's
    short axis is measured independently.

    ``ln_mask_path`` is the Bouget output NIfTI (see check_bouget.py — the
    runtime is GPU/TF1 and produced separately; this is the ready consumer).
    ``spacing_source`` may point at the CT/another NIfTI to borrow the affine
    orientation if the LN mask's own affine is unreliable; by default the axial
    axis is taken from the LN mask's affine.  finding_type='lymph_node',
    measure_kind='short_axis_axial'.
    """
    vol = volume if volume is not None else _stem_of(ln_mask_path)
    lm = mio.load_mask(ln_mask_path)
    roles = lm.roles
    if spacing_source is not None:
        # borrow orientation from a reference volume — only valid if it shares the
        # mask's voxel grid (else the borrowed si_axis indexes the wrong array axis)
        ref = mio.load_mask(spacing_source)
        if ref.mask.shape != lm.mask.shape or not np.allclose(ref.affine, lm.affine, atol=1e-3):
            raise ValueError("spacing_source must share the mask's voxel grid "
                             "(shape + affine); got a mismatched reference")
        roles = ref.roles
    si = roles.si_axis
    rows: list[dict] = []
    for i, comp in enumerate(G.find(lm.mask, lm.spacing, min_volume_mm3=min_volume_mm3)):
        short = comp.short_axis(plane_axis=si)
        if short <= 0:
            continue
        rows.append(_row(vol, "lymph_node", short,
                         os.path.basename(ln_mask_path), "short_axis_axial",
                         node_index=i, volume_mm3=round(comp.volume_mm3, 1)))
    return rows


# --------------------------------------------------------------------------- #
# 3) mass — RECIST bidimensional
# --------------------------------------------------------------------------- #
def measure_mass(mass_mask_path: str, volume: Optional[str] = None,
                 spacing_source: Optional[str] = None,
                 min_volume_mm3: float = _MIN_MASS_MM3) -> list[dict]:
    """One row per mass in a MedSAM2/other mass mask.

    A mass is reported RECIST-style ("mass measuring approximately 52x70 mm") ->
    per mass we take ``geometry.recist(submask, spacing, plane_axis=roles.si_axis)``
    and report the long-axis (the RECIST target measure) as ``size_mm`` with the
    short axis kept alongside.  finding_type='mass', measure_kind='recist'.

    ``mass_mask_path`` is a prompt-driven segmentation NIfTI (GPU, produced
    separately); this is the ready consumer.
    """
    vol = volume if volume is not None else _stem_of(mass_mask_path)
    lm = mio.load_mask(mass_mask_path)
    roles = lm.roles
    if spacing_source is not None:
        roles = mio.load_mask(spacing_source).roles
    si = roles.si_axis
    rows: list[dict] = []
    for i, comp in enumerate(G.find(lm.mask, lm.spacing, min_volume_mm3=min_volume_mm3)):
        rec = comp.recist(plane_axis=si)
        long_mm = rec["long_mm"]
        if long_mm <= 0:
            continue
        rows.append(_row(vol, "mass", long_mm, os.path.basename(mass_mask_path),
                         "recist", mass_index=i,
                         short_mm=round(rec["short_mm"], 1),
                         volume_mm3=round(comp.volume_mm3, 1)))
    return rows


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _stem_of(path: str) -> str:
    """VolumeName stem from a mask path: parent-dir name if the file is a
    canonical ``<stem>/<roi>.nii.gz``, else the filename without extensions."""
    parent = os.path.basename(os.path.dirname(os.path.normpath(path)))
    if parent:
        return parent
    base = os.path.basename(path)
    for ext in (".nii.gz", ".nii"):
        if base.endswith(ext):
            return base[: -len(ext)]
    return os.path.splitext(base)[0]


__all__ = ["measure_vessels", "measure_lymph_nodes", "measure_mass"]
