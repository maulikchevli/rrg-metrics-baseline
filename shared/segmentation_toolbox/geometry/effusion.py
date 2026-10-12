#!/usr/bin/env python3
"""Pleural effusion thickness per hemithorax — max perpendicular fluid depth.

Convention (from CT-RATE reports): effusion is reported as a *thickness in mm
per hemithorax* ("thickness 24 mm right / 37 mm left"), not a volume.  This is
the one genuinely unowned measurement primitive in the plan — every automated
effusion tool in the literature reports millilitres or a category.

Geometry:
  * split the TotalSegmentator pleural-effusion mask into the two hemithoraces
    by the Left-Right anatomical axis;
  * per side, thickness = the diameter of the largest sphere inscribed in that
    side's fluid = ``2 * max(EDT)`` — the maximum perpendicular fluid depth,
    mask-defined and rotation-invariant.

The Left/Right split needs the anatomical orientation (which array axis is L-R
and its polarity).  The midline defaults to the volume's geometric centre along
the L-R axis; pass ``midline_index`` (e.g. from a lung mask or body centroid)
for a body-anchored split.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from .engine import _as_bool, _spacing_arr
from .orientation import AxisRoles


def split_hemithoraces(mask: np.ndarray, roles: AxisRoles,
                       midline_index: Optional[float] = None):
    """(right_mask, left_mask, midline_index).  Splits along the L-R axis:
    voxels on the patient-left side of the midline -> ``left_mask``.  Uses the
    anatomical polarity so ``left``/``right`` are the *patient's*, not the
    image's."""
    m = _as_bool(mask)
    lr_axis = roles.lr_axis
    n = m.shape[lr_axis]
    if midline_index is None:
        midline_index = (n - 1) / 2.0
    idx = np.arange(n)
    # side toward patient-Left along this axis, respecting polarity
    if roles.lr_pos == "L":
        left_side = idx > midline_index      # increasing index -> Left
    else:  # lr_pos == 'R'
        left_side = idx < midline_index      # increasing index -> Right
    shape_bcast = [1, 1, 1]; shape_bcast[lr_axis] = n
    left_sel = left_side.reshape(shape_bcast)
    left_mask = m & left_sel
    right_mask = m & ~left_sel
    return right_mask, left_mask, float(midline_index)


def _max_inscribed_thickness(side_mask: np.ndarray, spacing) -> float:
    m = _as_bool(side_mask)
    if not m.any():
        return 0.0
    edt = ndi.distance_transform_edt(m, sampling=_spacing_arr(spacing))
    return float(2.0 * edt.max())


def effusion_thickness(mask: np.ndarray, spacing, roles: AxisRoles,
                       midline_index: Optional[float] = None,
                       min_volume_ml: float = 0.0) -> dict:
    """Per-hemithorax effusion thickness (mm) and volume (mL).

    Each connected fluid collection is measured on its OWN submask (so the
    inscribed sphere is bounded by the real fluid boundary, never clipped at an
    arbitrary midline cut), then assigned to a hemithorax by its centroid's
    Left-Right position relative to ``midline_index``.  This avoids the two
    failure modes of a hard midline cut: (a) clipping the inscribed sphere at the
    cut plane, and (b) splitting a single collection that straddles the midline.

    Returns ``{right_mm, left_mm, right_ml, left_ml, midline_index}``.  A side
    whose total fluid volume is below ``min_volume_ml`` is reported as 0 mm."""
    m = _as_bool(mask)
    sp = _spacing_arr(spacing)
    lr = roles.lr_axis
    n = m.shape[lr]
    mid = (n - 1) / 2.0 if midline_index is None else float(midline_index)
    left_is_high = roles.lr_pos == "L"  # increasing LR index -> patient Left?
    vox_ml = float(sp.prod()) / 1000.0

    sides = {"right": dict(mm=0.0, ml=0.0), "left": dict(mm=0.0, ml=0.0)}
    if m.any():
        # ndi.label on the full 1024^3 mask is the effusion bottleneck (7-95 s/vol);
        # label the bbox crop instead (identical components — the crop is the bbox
        # of ALL foreground) and add the crop's LR start back so the hemithorax
        # split still compares a FULL-frame centroid to the full-frame midline.
        from .engine import crop_to_bbox
        mc, crop_sl = crop_to_bbox(m, pad=0)
        lr0 = crop_sl[lr].start
        labels, n_comp = ndi.label(mc)
        objects = ndi.find_objects(labels)
        for lab, bbox in enumerate(objects, start=1):
            if bbox is None:
                continue
            sub = labels[bbox] == lab
            offset = bbox[lr].start
            lr_centroid = lr0 + offset + np.argwhere(sub).mean(0)[lr]
            on_high = lr_centroid > mid
            side = "left" if (on_high == left_is_high) else "right"
            # pad a background shell so a bbox-cropped (all-foreground) component
            # has a zero to measure the inscribed-sphere distance against.
            edt = ndi.distance_transform_edt(np.pad(sub, 1), sampling=sp)
            th = float(2.0 * edt.max())
            ml = float(sub.sum()) * vox_ml
            sides[side]["ml"] += ml
            sides[side]["mm"] = max(sides[side]["mm"], th)

    out = {"midline_index": mid}
    for name in ("right", "left"):
        below = sides[name]["ml"] < min_volume_ml
        out[f"{name}_mm"] = 0.0 if below else sides[name]["mm"]
        out[f"{name}_ml"] = sides[name]["ml"]
    return out


__all__ = ["split_hemithoraces", "effusion_thickness"]
