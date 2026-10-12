#!/usr/bin/env python3
"""Nodule position — deterministic anatomical localization from the masks.

The NLCSP structured screening report requires a nodule ``Anatomical location``
as a pick-list (RUL / RML / RLL / LUL / LLL), plus laterality; CT-RATE reports
also give lobe + laterality in 68% / 88% of nodules.  We read position off the
segmentation — a nodule's lobe is the TS lung-lobe mask it sits in — so position
is correct-by-construction, exactly like size.  All CPU, no GPU.

Per nodule we emit:
  * lobe            RUL/RML/RLL/LUL/LLL  (max overlap with the 5 TS lobe masks)
  * laterality      right/left           (from the lobe)
  * third           upper/middle/lower   (SI position within the lung extent)
  * peripheral_central                    (subpleural distance via lung EDT)
  * slice_index, diameter_mm, volume_mm3, lobe_overlap
"""
from __future__ import annotations

import os

import numpy as np
from scipy import ndimage as ndi

import measurect_io as mio
from geometry import engine as G

# TS lobe ROI -> (NLCSP code, laterality)
LOBE_TO_CODE = {
    "lung_upper_lobe_right": ("RUL", "right"),
    "lung_middle_lobe_right": ("RML", "right"),
    "lung_lower_lobe_right": ("RLL", "right"),
    "lung_upper_lobe_left": ("LUL", "left"),
    "lung_lower_lobe_left": ("LLL", "left"),
}
_SUBPLEURAL_MM = 10.0    # a nodule within this of the lung boundary -> peripheral
_MIN_NODULE_MM = 3.0


def _load_lobes(mask_dir):
    """{roi -> bool mask}, spacing, roles (from whichever lobe is present)."""
    lobes, spacing, roles = {}, None, None
    for roi in LOBE_TO_CODE:
        p = mio.ts_mask_path(mask_dir, roi)
        if os.path.isfile(p):
            lm = mio.load_mask(p)
            if lm.mask.any():
                lobes[roi] = lm.mask
                spacing, roles = lm.spacing, lm.roles
    return lobes, spacing, roles


def _third(centroid_vox, roles, si_lo, si_hi) -> str:
    """upper/middle/lower third by the nodule's S-I position within the lung.
    ``si_lo``/``si_hi`` = the lung's full-frame index extent along the S-I axis."""
    si = roles.si_axis
    frac = (float(centroid_vox[si]) - si_lo) / (si_hi - si_lo + 1e-6)   # 0=lo idx, 1=hi idx
    if roles.si_pos != "S":       # increasing index goes inferior -> flip
        frac = 1.0 - frac
    return "upper" if frac >= 2 / 3 else ("lower" if frac <= 1 / 3 else "middle")


class LungContext:
    """Per-volume lung geometry reused across all nodules in that volume.  The
    lung EDT is stored CROPPED to the lung bbox (``edt_offset`` maps a full-frame
    voxel into it) — the full-volume EDT on a 1024^3 lung mask was ~30-60 s/vol."""
    __slots__ = ("lobes", "lung_edt", "edt_offset", "si_lo", "si_hi", "spacing", "roles")

    def __init__(self, lobes, lung_edt, edt_offset, si_lo, si_hi, spacing, roles):
        self.lobes, self.lung_edt, self.edt_offset = lobes, lung_edt, edt_offset
        self.si_lo, self.si_hi = si_lo, si_hi
        self.spacing, self.roles = spacing, roles


def load_lung_context(mask_dir: str):
    """Load the 5 lobe masks + a (cropped) lung EDT once per volume.  None if
    lobes absent.  Lobe masks stay full-frame (indexed by nodule bbox); only the
    lung-union EDT is bbox-cropped for speed (exact interior distances)."""
    from geometry.engine import crop_to_bbox, bbox_slices
    lobes, spacing, roles = _load_lobes(mask_dir)
    if not lobes:
        return None
    lungs = None
    for m in lobes.values():
        lungs = m.copy() if lungs is None else (lungs | m)
    tight = bbox_slices(lungs, pad=0)          # full-frame lung extent (for the SI thirds)
    si = roles.si_axis
    si_lo, si_hi = float(tight[si].start), float(tight[si].stop - 1)
    lungs_c, crop_sl = crop_to_bbox(lungs, pad=1)   # +1 shell -> EDT interior is exact
    lung_edt = ndi.distance_transform_edt(lungs_c, sampling=spacing)
    edt_offset = np.array([s.start for s in crop_sl])
    return LungContext(lobes, lung_edt, edt_offset, si_lo, si_hi, spacing, roles)


def position_of(comp, ctx: "LungContext") -> dict:
    """Anatomical position of one nodule Component within a LungContext."""
    best, best_frac = None, 0.0
    for roi, m in ctx.lobes.items():
        ov = int((m[comp.bbox] & comp.submask).sum())
        frac = ov / max(comp.voxel_count, 1)
        if frac > best_frac:
            best, best_frac = roi, frac
    code, lat = LOBE_TO_CODE.get(best, ("", ""))
    cvox = comp.centroid_vox
    # subpleural depth from the CROPPED lung EDT: map the full-frame centroid into
    # the crop; a nodule outside the lung crop (juxtapleural) reads depth 0 -> peripheral.
    idx = tuple(int(round(cvox[a])) - int(ctx.edt_offset[a]) for a in range(3))
    if all(0 <= idx[a] < ctx.lung_edt.shape[a] for a in range(3)):
        depth = float(ctx.lung_edt[idx])
    else:
        depth = 0.0
    return dict(
        lobe=code, laterality=lat,
        third=_third(cvox, ctx.roles, ctx.si_lo, ctx.si_hi),
        peripheral_central="peripheral" if depth <= _SUBPLEURAL_MM else "central",
        subpleural_mm=round(depth, 1),
        slice_index=int(round(cvox[ctx.roles.si_axis])),
        lobe_overlap=round(best_frac, 2),
    )


def nodule_positions(mask_dir: str, min_diam_mm: float = _MIN_NODULE_MM):
    """One position record per lung nodule in ``<mask_dir>/lung_nodules.nii.gz``.
    Returns [] if the nodule or lobe masks are absent."""
    p = mio.ts_mask_path(mask_dir, "lung_nodules")
    if not os.path.isfile(p):
        return []
    lm = mio.load_mask(p)
    if not lm.mask.any():
        return []
    ctx = load_lung_context(mask_dir)
    if ctx is None:
        return []
    out = []
    min_vol = (np.pi / 6.0) * (min_diam_mm ** 3)
    for comp in G.find(lm.mask, lm.spacing, min_volume_mm3=min_vol):
        out.append(dict(**position_of(comp, ctx),
                        diameter_mm=round(comp.diameter(), 1),
                        volume_mm3=round(comp.volume_mm3, 1)))
    out.sort(key=lambda r: r["volume_mm3"], reverse=True)
    return out


__all__ = ["LOBE_TO_CODE", "LungContext", "load_lung_context", "position_of",
           "nodule_positions"]
