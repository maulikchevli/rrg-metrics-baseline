#!/usr/bin/env python3
"""
MeasureCT geometry engine — deterministic measurements over 3D masks.

Every number a report cites is a *deterministic geometry function of a
segmentation mask* (correct-by-construction), never a decoder token.  This
module is the fixed measurement API, adapted from the FactCheXcker primitive
vocabulary (2411.18672) and extended to 3D + multi-class:

    find        connected findings in a mask
    diameter    canonical single size = maximum caliper (long axis)
    long_axis   maximum Feret diameter (mm)
    short_axis  minimum Feret width  (mm)  — lymph-node convention
    thickness   maximal inscribed-sphere diameter (mm) — effusion convention
    volume      voxel count x voxel volume (mm^3 / mL)
    recist      in-plane bidimensional (long, short) in the max-area axial slice
    hu_stats    intensity statistics of a mask over a co-registered HU volume

Contract
--------
* A mask is a boolean ``numpy.ndarray`` of shape ``(n0, n1, n2)`` in *any*
  axis order.
* ``spacing`` is a 3-tuple ``(s0, s1, s2)`` of millimetres-per-voxel aligned to
  the mask axes (``nibabel``: ``img.header.get_zooms()`` matches
  ``np.asarray(img.dataobj)``).
* All linear results are millimetres, volumes mm^3 (helper for mL).
* Distances assume an **axis-aligned (diagonal) affine** — true for CT-RATE /
  TotalSegmentator masks (no in-plane rotation).  A general rotated affine
  would need the full affine; we deliberately do not handle that here and it is
  documented so a caller cannot be silently wrong.
* Feret calipers are measured **centre-to-centre** between voxel centres, so a
  run of ``k`` collinear voxels measures ``(k-1) * spacing``.  This is a
  ~1-voxel underestimate versus an edge-to-edge caliper, well inside the
  within-2 mm tolerance band the benchmark scores on, and it is deterministic.

No GPU, no I/O, no model — pure geometry, unit-tested on synthetic masks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

try:  # fast 3D connected components; fall back to scipy if unavailable
    import cc3d  # type: ignore
    _HAVE_CC3D = True
except Exception:  # pragma: no cover
    _HAVE_CC3D = False

Spacing = Sequence[float]


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _as_bool(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask)
    if m.ndim != 3:
        raise ValueError(f"mask must be 3D, got shape {m.shape}")
    return m.astype(bool, copy=False)


def _spacing_arr(spacing: Spacing) -> np.ndarray:
    s = np.asarray(spacing, dtype=float)
    if s.shape != (3,):
        raise ValueError(f"spacing must be length-3, got {s!r}")
    if np.any(s <= 0):
        raise ValueError(f"spacing must be positive, got {s!r}")
    return s


def voxel_volume_mm3(spacing: Spacing) -> float:
    return float(np.prod(_spacing_arr(spacing)))


# --------------------------------------------------------------------------- #
# bounding-box crop (perf) — EDT / centerline over a tiny structure in a large
# volume (e.g. the aorta in a 1024x1024x256 CT-RATE recon) is dominated by the
# full-array Euclidean distance transform.  Cropping to the object's bbox first
# gives *identical* interior distances (the nearest background of any foreground
# voxel is adjacent to the object surface, always inside bbox+1) at ~1000x less
# work.  Pure helper — callers whose outputs are position-invariant (max/mean
# diameter, thickness value, station partition) can crop with zero result change.
# --------------------------------------------------------------------------- #
def bbox_slices(mask: np.ndarray, pad: int = 1) -> Optional[tuple]:
    """Tight bounding-box ``(slice, slice, slice)`` of the True voxels, grown by
    ``pad`` on every side (clamped to the array).  ``None`` for an empty mask."""
    m = _as_bool(mask)
    if not m.any():
        return None
    sl = ndi.find_objects(m.view(np.uint8))[0]
    return tuple(slice(max(0, s.start - pad), min(m.shape[i], s.stop + pad))
                 for i, s in enumerate(sl))


def crop_to_bbox(mask: np.ndarray, pad: int = 1):
    """``(cropped_mask, slices)`` — the bbox-cropped mask (``pad``-voxel margin
    where the object is interior; clamped on any boundary-flush face) and the
    slice tuple that produced it.  Empty mask -> mask unchanged and ``None``.

    Why an EDT on the crop equals the full-volume EDT for every foreground voxel:
    ``scipy.ndimage.distance_transform_edt`` treats out-of-array voxels as
    background, so a boundary-flush face is handled identically in the crop and
    the full array; and for an interior object the ``pad``-voxel background
    margin already contains the nearest background of every foreground voxel.
    (Exact for the inscribed production path; the axial per-slice Feret differs
    only at floating-point ULP, ~1e-14 mm.)"""
    sl = bbox_slices(mask, pad=pad)
    if sl is None:
        return _as_bool(mask), None
    return _as_bool(mask)[sl], sl


# --------------------------------------------------------------------------- #
# volume
# --------------------------------------------------------------------------- #
def volume(mask: np.ndarray, spacing: Spacing) -> float:
    """Mask volume in mm^3."""
    m = _as_bool(mask)
    return float(m.sum()) * voxel_volume_mm3(spacing)


def volume_ml(mask: np.ndarray, spacing: Spacing) -> float:
    """Mask volume in millilitres (cm^3)."""
    return volume(mask, spacing) / 1000.0


# --------------------------------------------------------------------------- #
# point clouds / hulls (basis for Feret calipers)
# --------------------------------------------------------------------------- #
def _surface_voxels(mask: np.ndarray) -> np.ndarray:
    """(N,3) int voxel indices on the object border (6-connectivity erosion)."""
    m = _as_bool(mask)
    if not m.any():
        return np.empty((0, 3), dtype=np.int64)
    eroded = ndi.binary_erosion(m, border_value=0)
    surf = m & ~eroded
    if not surf.any():  # tiny/flat object: use all voxels
        surf = m
    return np.argwhere(surf)


def _points_mm(coords: np.ndarray, spacing: Spacing) -> np.ndarray:
    return coords.astype(float) * _spacing_arr(spacing)[None, :]


def _hull_or_points(points: np.ndarray) -> np.ndarray:
    """Convex-hull vertices when possible (fast + exact for Feret); else the raw
    points.  Degenerate (collinear/coplanar) sets fall back to all points."""
    if len(points) <= 4:
        return points
    try:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(points)
        return points[hull.vertices]
    except Exception:
        return points


def _extreme_points_mm(mask: np.ndarray, spacing: Spacing) -> np.ndarray:
    """Hull vertices (in mm) of the object's surface voxels."""
    coords = _surface_voxels(mask)
    if len(coords) == 0:
        return np.empty((0, 3), dtype=float)
    return _hull_or_points(_points_mm(coords, spacing))


# --------------------------------------------------------------------------- #
# Feret calipers
# --------------------------------------------------------------------------- #
def max_feret(mask: np.ndarray, spacing: Spacing):
    """Maximum Feret diameter (mm) and the two millimetre endpoints achieving it.

    Returns ``(0.0, None)`` for an empty or single-voxel object.
    """
    pts = _extreme_points_mm(mask, spacing)
    if len(pts) < 2:
        return 0.0, None
    # pairwise squared distances over hull vertices (hull is small)
    diff = pts[:, None, :] - pts[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    i, j = np.unravel_index(int(np.argmax(d2)), d2.shape)
    return float(np.sqrt(d2[i, j])), (pts[i], pts[j])


def min_feret(mask: np.ndarray, spacing: Spacing) -> float:
    """Approximate minimum Feret width (mm): the smallest distance between two
    parallel supporting planes.  Approximated by the minimum projection width
    over the convex-hull face normals (exact for the vertex-face contact case;
    a mild over-estimate for edge-edge contact — standard practice)."""
    coords = _surface_voxels(mask)
    if len(coords) == 0:
        return 0.0
    pts = _points_mm(coords, spacing)
    if len(pts) < 2:
        return 0.0
    try:
        from scipy.spatial import ConvexHull

        hull = ConvexHull(pts)
    except Exception:
        # degenerate: fall back to smallest axis-aligned extent
        ext = pts.max(0) - pts.min(0)
        nz = ext[ext > 0]
        return float(nz.min()) if len(nz) else 0.0
    verts = pts[hull.vertices]
    normals = hull.equations[:, :3]  # unit outward normals
    proj = verts @ normals.T  # (V, F)
    widths = proj.max(0) - proj.min(0)
    return float(widths.min())


def long_axis(mask: np.ndarray, spacing: Spacing) -> float:
    """Longest caliper across the object in any direction (mm)."""
    return max_feret(mask, spacing)[0]


def short_axis(mask: np.ndarray, spacing: Spacing,
               plane_axis: Optional[int] = None) -> float:
    """Short-axis diameter (mm).

    Default (``plane_axis=None``): 3D minimum Feret width — the smallest caliper
    over all orientations.  With ``plane_axis`` set (the through-plane / axial
    axis), uses the radiology convention: within the object's maximum-area axial
    slice, the diameter perpendicular to that slice's in-plane long axis.
    """
    if plane_axis is None:
        return min_feret(mask, spacing)
    r = recist(mask, spacing, plane_axis=plane_axis)
    return r["short_mm"]


def diameter(mask: np.ndarray, spacing: Spacing) -> float:
    """Canonical single size reported for a finding = the long-axis caliper."""
    return long_axis(mask, spacing)


# --------------------------------------------------------------------------- #
# RECIST (in-plane bidimensional)
# --------------------------------------------------------------------------- #
def _inplane_axes(plane_axis: int) -> tuple[int, int]:
    return tuple(a for a in (0, 1, 2) if a != plane_axis)  # type: ignore[return-value]


def _feret_2d(points2d: np.ndarray):
    """(long_mm, short_mm) of a 2D point cloud: max caliper and the width
    perpendicular to it."""
    if len(points2d) < 2:
        return 0.0, 0.0
    hull = _hull_or_points(points2d)
    diff = hull[:, None, :] - hull[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)
    i, j = np.unravel_index(int(np.argmax(d2)), d2.shape)
    long_len = float(np.sqrt(d2[i, j]))
    if long_len == 0:
        return 0.0, 0.0
    u = (hull[j] - hull[i]) / long_len  # long-axis unit vector
    v = np.array([-u[1], u[0]])  # perpendicular in-plane
    proj_v = points2d @ v
    short_len = float(proj_v.max() - proj_v.min())
    return long_len, short_len


def recist(mask: np.ndarray, spacing: Spacing, plane_axis: int = 0) -> dict:
    """RECIST-1.1-style bidimensional measurement in the object's largest axial
    slice.  ``plane_axis`` = the through-plane (superior-inferior) axis index.

    Returns ``{long_mm, short_mm, slice_index, area_mm2}``.
    """
    m = _as_bool(mask)
    sp = _spacing_arr(spacing)
    if not m.any():
        return dict(long_mm=0.0, short_mm=0.0, slice_index=-1, area_mm2=0.0)
    ax0, ax1 = _inplane_axes(plane_axis)
    inplane_sp = np.array([sp[ax0], sp[ax1]])
    px_area = float(inplane_sp.prod())
    areas = m.sum(axis=(ax0, ax1))  # voxels per slice along plane_axis
    k = int(np.argmax(areas))
    sl = [slice(None)] * 3
    sl[plane_axis] = k
    slab = np.asarray(m[tuple(sl)])  # 2D
    pts = np.argwhere(slab).astype(float) * inplane_sp[None, :]
    long_mm, short_mm = _feret_2d(pts)
    return dict(long_mm=long_mm, short_mm=short_mm, slice_index=k,
                area_mm2=float(areas[k]) * px_area)


# --------------------------------------------------------------------------- #
# thickness (maximal inscribed sphere) — effusion / fluid-depth convention
# --------------------------------------------------------------------------- #
def thickness(mask: np.ndarray, spacing: Spacing):
    """Maximal thickness (mm) = diameter of the largest sphere inscribed in the
    mask, computed from the anisotropic Euclidean distance transform.  This is
    the max-perpendicular-fluid-depth primitive for pleural effusion.

    Returns ``(thickness_mm, centre_voxel_index_tuple)``.  ``(0.0, None)`` for
    an empty mask.
    """
    m = _as_bool(mask)
    if not m.any():
        return 0.0, None
    sp = _spacing_arr(spacing)
    edt = ndi.distance_transform_edt(m, sampling=sp)
    idx = np.unravel_index(int(np.argmax(edt)), edt.shape)
    return float(2.0 * edt[idx]), tuple(int(i) for i in idx)


# --------------------------------------------------------------------------- #
# HU statistics
# --------------------------------------------------------------------------- #
def hu_stats(volume_hu: np.ndarray, mask: np.ndarray,
             percentiles: Sequence[int] = (10, 50, 90)) -> dict:
    """Intensity statistics of ``volume_hu`` inside ``mask``.  The caller is
    responsible for passing a correctly-rescaled HU volume (watch the CT-RATE
    double-rescale guard)."""
    vol = np.asarray(volume_hu)
    m = _as_bool(mask)
    if vol.shape != m.shape:
        raise ValueError(f"volume {vol.shape} and mask {m.shape} shape mismatch")
    vals = vol[m]
    if vals.size == 0:
        return dict(n_voxels=0, mean=None, std=None, min=None, max=None,
                    **{f"p{p}": None for p in percentiles})
    vals = vals.astype(float)
    out = dict(n_voxels=int(vals.size), mean=float(vals.mean()),
               std=float(vals.std()), min=float(vals.min()),
               max=float(vals.max()))
    for p, q in zip(percentiles, np.percentile(vals, percentiles)):
        out[f"p{p}"] = float(q)
    return out


# --------------------------------------------------------------------------- #
# PCA extents (helper, exposed for callers that want principal-axis lengths)
# --------------------------------------------------------------------------- #
def pca_extents(mask: np.ndarray, spacing: Spacing):
    """(extents_mm, axes) — object caliper along each principal axis (descending)
    and the corresponding unit axes (columns).  Empty -> zeros."""
    coords = np.argwhere(_as_bool(mask))
    if len(coords) == 0:
        return np.zeros(3), np.eye(3)
    pts = _points_mm(coords, spacing)
    c = pts.mean(0)
    cov = np.cov((pts - c).T)
    if not np.all(np.isfinite(cov)):
        return np.zeros(3), np.eye(3)
    w, V = np.linalg.eigh(np.atleast_2d(cov))
    order = np.argsort(w)[::-1]
    V = V[:, order]
    proj = (pts - c) @ V
    extents = proj.max(0) - proj.min(0)
    return extents, V


# --------------------------------------------------------------------------- #
# find — connected findings
# --------------------------------------------------------------------------- #
@dataclass
class Component:
    """One connected finding within a mask."""
    label: int
    voxel_count: int
    volume_mm3: float
    bbox: tuple                       # (slice, slice, slice) into the full mask
    centroid_vox: tuple              # (z, y, x) index-space centroid
    centroid_mm: tuple               # physical centroid (mm)
    spacing: tuple
    submask: np.ndarray = field(repr=False)  # cropped boolean mask (bbox)

    # convenience measurements over this component's cropped mask
    def diameter(self) -> float:
        return diameter(self.submask, self.spacing)

    def long_axis(self) -> float:
        return long_axis(self.submask, self.spacing)

    def short_axis(self, plane_axis: Optional[int] = None) -> float:
        return short_axis(self.submask, self.spacing, plane_axis=plane_axis)

    def thickness(self):
        return thickness(self.submask, self.spacing)

    def recist(self, plane_axis: int = 0) -> dict:
        return recist(self.submask, self.spacing, plane_axis=plane_axis)


def find(mask: np.ndarray, spacing: Spacing, min_volume_mm3: float = 0.0,
         connectivity: int = 26) -> list[Component]:
    """Connected components of ``mask`` as :class:`Component` objects, sorted by
    volume (descending) and filtered by ``min_volume_mm3``."""
    m = _as_bool(mask)
    sp = _spacing_arr(spacing)
    if not m.any():
        return []
    if _HAVE_CC3D:
        labels = cc3d.connected_components(m, connectivity=connectivity)
    else:  # scipy fallback: 26- or 6-connectivity
        structure = np.ones((3, 3, 3)) if connectivity == 26 else None
        labels, _ = ndi.label(m, structure=structure)
    vox_vol = float(sp.prod())
    objects = ndi.find_objects(labels)
    comps: list[Component] = []
    for lab, bbox in enumerate(objects, start=1):
        if bbox is None:
            continue
        sub = labels[bbox] == lab
        n = int(sub.sum())
        vol = n * vox_vol
        if vol < min_volume_mm3:
            continue
        offset = np.array([s.start for s in bbox], dtype=float)
        local_c = np.argwhere(sub).mean(0)
        cvox = offset + local_c
        cmm = cvox * sp
        comps.append(Component(
            label=lab, voxel_count=n, volume_mm3=vol, bbox=bbox,
            centroid_vox=tuple(float(x) for x in cvox),
            centroid_mm=tuple(float(x) for x in cmm),
            spacing=tuple(float(x) for x in sp), submask=sub,
        ))
    comps.sort(key=lambda c: c.volume_mm3, reverse=True)
    return comps


__all__ = [
    "Component", "find", "volume", "volume_ml", "voxel_volume_mm3",
    "diameter", "long_axis", "short_axis", "max_feret", "min_feret",
    "recist", "thickness", "hu_stats", "pca_extents",
    "bbox_slices", "crop_to_bbox",
]
