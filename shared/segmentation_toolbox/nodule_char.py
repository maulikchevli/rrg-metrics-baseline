#!/usr/bin/env python3
"""Nodule characterization — density Type + margin/Spiculation from mask + HU.

The NLCSP structured screening report grades every nodule by more than size:

  * Type          solid / part-solid / non-solid (ground-glass)   [density]
  * Solid core Ø  the solid-component diameter (the staged dimension of a
                  part-solid nodule in Lung-RADS / PanCan)
  * Spiculation   smooth / lobulated / spiculated                 [margin]

Both are *correct-by-construction* functions of the segmentation mask + the
co-registered CT HU, exactly like size — no decoder token, provenance
``mask-geometry``.  Density uses the standard lung-screening solid-component
threshold (voxels above ``solid_hu`` = solid tissue); margin uses the mask's
3-D convex-solidity (a spiculated/lobulated nodule has spikes/concavities, so
its volume is a small fraction of its convex hull).

VALIDATION NOTE: CT-RATE reports rarely state Type/Spiculation as structured
fields, so unlike size these are validated on SYNTHETIC nodules with known
density/shape (see tests) and characterized distributionally on the real set;
the honest real-GT accuracy check awaits a structured-annotation cohort (NLST /
LIDC give both).  Thresholds are the published screening conventions, exposed
as parameters, not tuned to a metric.
"""
from __future__ import annotations

import numpy as np

from geometry import engine as G

# lung-screening density conventions (HU)
SOLID_HU = -100.0        # voxels above this = solid component (Fleischner/PanCan usage)
GGO_FLOOR_HU = -800.0    # below this is air/emphysema, not ground-glass tissue
# density Type thresholds on the solid fraction
_SOLID_FRAC_SOLID = 0.90
_SOLID_FRAC_GGO = 0.10
# margin (convex-solidity) bands.  Approximate surrogates, NOT calibrated to
# radiologist margin GT.  KEY property (measured on synthetic balls/stars): the
# SPICULATED cut at 0.60 is robust to size — a voxelized SMOOTH sphere never
# drops below ~0.73 even at 7-10 mm, while a spiculated star reads ~0.30 — so a
# solidity<0.60 spiculated flag is reliable across nodule sizes.  The
# smooth-vs-lobulated split IS size-dependent (a smooth 10 mm ball reads ~0.73
# = would-be "lobulated"), so it is only assigned above ``_MARGIN_MIN_DIAM_MM``
# and the raw solidity is always reported for downstream/LIDC calibration.
_SOLIDITY_SMOOTH = 0.80
_SOLIDITY_LOBULATED = 0.60
_MARGIN_MIN_DIAM_MM = 12.0    # below this, smooth/lobulated is unreliable -> "unknown"
# calcification: a predominantly calcific (benign) nodule reads high HU and is
# nearly all solid.  Calcium starts ~130 HU; require both a high central density
# (median HU, robust to partial-volume rim) AND a high solid fraction so a partly
# calcified spiculated mass is NOT called "calcified".
_CALCIFIED_HU = 130.0
_CALCIFIED_SOLID_FRAC = 0.80


def density_stats(hu_crop: np.ndarray, mask_crop: np.ndarray,
                  solid_hu: float = SOLID_HU) -> dict:
    """HU statistics + solid fraction of one nodule.  ``hu_crop`` and
    ``mask_crop`` must be aligned (same crop / grid)."""
    m = G._as_bool(mask_crop)
    vals = np.asarray(hu_crop)[m].astype(float)
    if vals.size == 0:
        return dict(n_voxels=0, mean_hu=None, median_hu=None, solid_fraction=None)
    return dict(n_voxels=int(vals.size), mean_hu=float(vals.mean()),
                median_hu=float(np.median(vals)),
                solid_fraction=float((vals > solid_hu).mean()))


def density_type(solid_fraction: float, mean_hu: float,
                 ggo_floor_hu: float = GGO_FLOOR_HU) -> str:
    """solid / part_solid / non_solid from the solid fraction.  A collection
    that is essentially all-solid -> solid; essentially no solid component ->
    non_solid (ground-glass), provided it is denser than air; otherwise
    part_solid.  ``unknown`` if the mean HU is implausible for lung tissue."""
    if solid_fraction is None or mean_hu is None:
        return "unknown"
    if solid_fraction >= _SOLID_FRAC_SOLID:
        return "solid"
    if solid_fraction <= _SOLID_FRAC_GGO:
        # distinguish true ground-glass from an air pocket / emphysema
        return "non_solid" if mean_hu >= ggo_floor_hu else "unknown"
    return "part_solid"


# the 8 corner offsets of a unit voxel (in voxel units, centre at 0)
_CORNERS = np.array([[dz, dy, dx] for dz in (-0.5, 0.5)
                     for dy in (-0.5, 0.5) for dx in (-0.5, 0.5)])
# min voxels for a meaningful 3-D convex hull (a few-voxel blob has no reliable
# margin — the hull is dominated by discretization, not shape).
_MIN_HULL_VOXELS = 150


def convex_solidity(mask_crop: np.ndarray, spacing) -> float | None:
    """volume / convex-hull-volume in (0, 1].  1 = convex (smooth ball); < 1 =
    spiky / lobulated (spiculation surrogate).  The hull is taken over the voxel
    CORNERS (not centres) so it encloses the full voxel volume — otherwise a
    small object's surface-centre hull under-encloses it and the ratio exceeds 1
    (was the bug).  ``None`` if the object is too small / degenerate to give a
    reliable 3-D hull."""
    m = G._as_bool(mask_crop)
    n = int(m.sum())
    if n < _MIN_HULL_VOXELS:
        return None
    surf = G._surface_voxels(m).astype(float)          # (S,3) voxel indices
    # shape-degeneracy guard: a flat slab / thin sheet / line has genuine 3-D
    # extent < ~3 voxels along some axis; its corner-hull is inflated only by the
    # +/-0.5 corner offsets, giving a meaningless solidity ~1.0 ("smooth").  These
    # are exactly the vessel/fissure fragments margin must NOT call smooth -> None.
    if (surf.max(0) - surf.min(0) + 1).min() <= 2:
        return None
    sp = G._spacing_arr(spacing)
    corners = (surf[:, None, :] + _CORNERS[None, :, :]).reshape(-1, 3) * sp[None, :]
    try:
        from scipy.spatial import ConvexHull
        hull_vol = float(ConvexHull(corners).volume)
    except Exception:
        return None
    if hull_vol <= 0:
        return None
    vol_mm3 = n * G.voxel_volume_mm3(spacing)
    return float(min(vol_mm3 / hull_vol, 1.0))


def margin_category(solidity: float | None) -> str:
    """smooth / lobulated / spiculated from convex-solidity (None -> unknown)."""
    if solidity is None:
        return "unknown"
    if solidity >= _SOLIDITY_SMOOTH:
        return "smooth"
    if solidity >= _SOLIDITY_LOBULATED:
        return "lobulated"
    return "spiculated"


def characterize_nodule(comp: "G.Component", hu_volume: np.ndarray,
                        solid_hu: float = SOLID_HU) -> dict:
    """Full NLCSP-style characterization of one nodule :class:`geometry.Component`
    given the co-registered CT HU volume (same array grid as the mask).

    Returns ``{type, solid_fraction, mean_hu, median_hu, solid_core_diameter_mm,
    solidity, margin, spiculated}`` — all mask-geometry / HU derived.

    CAVEAT (partial volume): a small solid nodule's rim voxels average with
    surrounding lung air, depressing its solid fraction, so sub-cm nodules skew
    toward part-solid.  Margin is likewise unreliable below ~150 voxels (returned
    ``unknown``).  Real-GT calibration of both awaits a LIDC/NLST annotation set."""
    hu_crop = np.asarray(hu_volume)[comp.bbox]
    m = comp.submask
    ds = density_stats(hu_crop, m, solid_hu=solid_hu)
    dtype = density_type(ds["solid_fraction"], ds["mean_hu"])
    # solid-core diameter: the largest connected solid sub-region's long axis
    solid_core_d = 0.0
    if ds["solid_fraction"]:
        solid_mask = m & (hu_crop > solid_hu)
        cc = G.find(solid_mask, comp.spacing)
        if cc:
            solid_core_d = round(cc[0].diameter(), 1)
    solidity = convex_solidity(m, comp.spacing)
    # the solidity<0.60 spiculated flag is size-robust; the smooth/lobulated split
    # is not, so only assign a full margin category for nodules >= 12 mm — smaller
    # ones get spiculated (if clearly so) or "unknown".  Raw solidity always kept.
    diam = comp.diameter()
    if solidity is None:
        margin = "unknown"
    elif solidity < _SOLIDITY_LOBULATED:
        margin = "spiculated"
    elif diam >= _MARGIN_MIN_DIAM_MM:
        margin = margin_category(solidity)
    else:
        margin = "unknown"
    # calcified: predominantly calcific density (high central HU + nearly all-solid).
    # median_hu is used (robust to partial-volume rim) with mean_hu as fallback.
    central_hu = ds["median_hu"] if ds["median_hu"] is not None else ds["mean_hu"]
    calcified = bool(
        central_hu is not None and ds["solid_fraction"] is not None
        and central_hu > _CALCIFIED_HU and ds["solid_fraction"] >= _CALCIFIED_SOLID_FRAC
    )
    return dict(
        type=dtype,
        solid_fraction=None if ds["solid_fraction"] is None else round(ds["solid_fraction"], 2),
        mean_hu=None if ds["mean_hu"] is None else round(ds["mean_hu"], 0),
        median_hu=None if ds["median_hu"] is None else round(ds["median_hu"], 0),
        solid_core_diameter_mm=solid_core_d,
        solidity=None if solidity is None else round(solidity, 2),
        margin=margin,
        spiculated=(margin == "spiculated"),
        calcified=calcified,
    )


__all__ = ["SOLID_HU", "density_stats", "density_type", "convex_solidity",
           "margin_category", "characterize_nodule"]
