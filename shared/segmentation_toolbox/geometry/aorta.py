#!/usr/bin/env python3
"""Aorta station diameter — centerline max-inscribed cross-section.

Convention (from CT-RATE reports): a diameter at a named station ("ascending
aorta 40 mm", "arch 30 mm").  Geometry:

  1. skeletonize the TotalSegmentator aorta mask -> centerline voxels;
  2. station-diameter = the diameter of the largest sphere inscribed in the
     vessel at each centerline voxel = ``2 * EDT(mask)`` there (the max-inscribed
     cross-section — for a tube of lumen D the centerline EDT is D/2, so the
     inscribed diameter recovers D and is robust to centerline-tangent error);
  3. partition the centerline into ascending / arch / descending using the
     anatomical orientation, and report the max inscribed diameter per station.

An optional ``method="cross_section"`` measures the max-Feret diameter of the
vessel in the plane perpendicular to the local centerline tangent (the reported
"max transverse diameter" convention) instead of the inscribed diameter.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from .engine import _feret_2d, _spacing_arr, _as_bool, crop_to_bbox
from .orientation import AxisRoles


# --------------------------------------------------------------------------- #
# centerline
# --------------------------------------------------------------------------- #
def _edt_mm(mask: np.ndarray, spacing) -> np.ndarray:
    return ndi.distance_transform_edt(_as_bool(mask), sampling=_spacing_arr(spacing))


def centerline_voxels(mask: np.ndarray, spacing=(1, 1, 1),
                      edt: Optional[np.ndarray] = None) -> np.ndarray:
    """(N,3) voxel indices of the medial ridge = regional maxima of the
    Euclidean distance transform.  This is the definition of the medial axis and
    is far more robust than thinning-based skeletonization, which degenerates on
    symmetric tubes.  At a ridge voxel ``2 * EDT`` is the local inscribed vessel
    diameter."""
    from skimage.morphology import local_maxima, skeletonize

    m = _as_bool(mask)
    if not m.any():
        return np.empty((0, 3), dtype=np.int64)
    if edt is None:
        edt = _edt_mm(m, spacing)
    ridge = local_maxima(edt, connectivity=3) & m
    if ridge.sum() < 2:  # tiny/degenerate object -> fall back to thinning
        ridge = skeletonize(m)
        if ridge.sum() < 1:
            ridge = m  # last resort: whole mask
    return np.argwhere(ridge)


# --------------------------------------------------------------------------- #
# ordered path (for tangents / cross-section method)
# --------------------------------------------------------------------------- #
def _order_longest_path(coords: np.ndarray) -> np.ndarray:
    """Order skeleton voxels along the longest path (tree-diameter double-BFS on
    the 26-connectivity skeleton graph).  Robust to small side-branches."""
    if len(coords) <= 2:
        return coords
    import collections

    index = {tuple(c): i for i, c in enumerate(coords)}
    nbrs = collections.defaultdict(list)
    offs = [d for d in np.ndindex(3, 3, 3) if d != (1, 1, 1)]
    offs = [np.array(d) - 1 for d in offs]
    for i, c in enumerate(coords):
        for d in offs:
            key = tuple(c + d)
            j = index.get(key)
            if j is not None:
                nbrs[i].append(j)

    def bfs(src):
        seen = {src: -1}
        order = [src]
        q = collections.deque([src])
        last = src
        while q:
            u = q.popleft()
            last = u
            for v in nbrs[u]:
                if v not in seen:
                    seen[v] = u
                    q.append(v)
        return last, seen

    a, _ = bfs(0)
    b, parent = bfs(a)
    path = []
    cur = b
    while cur != -1:
        path.append(cur)
        cur = parent[cur]
    return coords[path[::-1]]


# --------------------------------------------------------------------------- #
# diameter profiles
# --------------------------------------------------------------------------- #
def inscribed_diameters(mask: np.ndarray, spacing, centerline: Optional[np.ndarray] = None):
    """(centerline_coords, diameters_mm) — inscribed-sphere diameter (2*EDT) at
    each centerline voxel."""
    m = _as_bool(mask)
    if centerline is None:
        # crop to the vessel bbox before the EDT — interior distances (hence the
        # inscribed diameters and the position-invariant station partition) are
        # identical, at ~1000x less work on a large recon (see engine.crop_to_bbox).
        m, _sl = crop_to_bbox(m, pad=1)
    edt = _edt_mm(m, spacing)
    cl = centerline_voxels(m, spacing, edt=edt) if centerline is None else centerline
    if len(cl) == 0:
        return cl, np.empty(0)
    d = 2.0 * edt[cl[:, 0], cl[:, 1], cl[:, 2]]
    return cl, d


def _plane_basis(tangent: np.ndarray):
    t = tangent / (np.linalg.norm(tangent) + 1e-12)
    a = np.array([1.0, 0, 0]) if abs(t[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(t, a); u /= (np.linalg.norm(u) + 1e-12)
    v = np.cross(t, u)
    return u, v


def cross_section_diameters(mask: np.ndarray, spacing, r_max_mm: float = 40.0,
                            step_mm: float = 0.5):
    """(ordered_coords, long_mm, short_mm) — measure the vessel cross-section in
    the plane perpendicular to the local centerline tangent at each ordered
    centerline point.  ``long`` = max-Feret transverse diameter; ``short`` =
    min-Feret (robust to slight obliquity: an oblique cut of a circular tube is
    an ellipse whose minor axis equals the true lumen diameter)."""
    m, _sl = crop_to_bbox(_as_bool(mask), pad=1)  # perp-plane sampling is O(centerline); crop first
    sp = _spacing_arr(spacing)
    cl = _order_longest_path(centerline_voxels(m, spacing))
    if len(cl) < 3:
        return cl, np.empty(0), np.empty(0)
    clf = cl.astype(float)
    # smoothed tangents via central differences over a small window
    win = 2
    tangents = np.zeros_like(clf)
    for i in range(len(clf)):
        lo = max(0, i - win); hi = min(len(clf) - 1, i + win)
        tangents[i] = (clf[hi] - clf[lo]) * sp  # physical direction
    grid = np.arange(-r_max_mm, r_max_mm + step_mm, step_mm)
    aa, bb = np.meshgrid(grid, grid, indexing="ij")
    flat_ab = np.stack([aa.ravel(), bb.ravel()], axis=1)  # (P,2) mm
    longs, shorts = [], []
    shape = np.array(m.shape)
    for p, t in zip(clf, tangents):
        u, v = _plane_basis(t)
        offs_mm = flat_ab[:, 0:1] * u[None, :] + flat_ab[:, 1:2] * v[None, :]
        vox = np.round(p[None, :] + offs_mm / sp[None, :]).astype(int)
        ok = np.all((vox >= 0) & (vox < shape[None, :]), axis=1)
        hit = np.zeros(len(vox), bool)
        hit[ok] = m[vox[ok, 0], vox[ok, 1], vox[ok, 2]]
        sec = hit.reshape(aa.shape)
        if not sec.any():
            longs.append(0.0); shorts.append(0.0); continue
        # connected cross-section containing the centre pixel
        lab, _ = ndi.label(sec)
        cc = lab[aa.shape[0] // 2, aa.shape[1] // 2]
        if cc == 0:  # centre not in fluid (thin skeleton drift): take largest
            counts = np.bincount(lab.ravel()); counts[0] = 0
            cc = int(counts.argmax())
        pts = flat_ab[(lab == cc).ravel()]
        lo, sh = _feret_2d(pts)
        longs.append(lo); shorts.append(sh)
    return cl, np.array(longs), np.array(shorts)


# --------------------------------------------------------------------------- #
# axial transverse diameter (the REPORTED convention)
# --------------------------------------------------------------------------- #
# CT-RATE reports the aorta's max transverse diameter measured on AXIAL slices
# ("ascending aorta 40 mm"), NOT the inscribed/minor axis.  For ascending and
# descending aorta (roughly cranio-caudal) an axial cut is ~perpendicular so its
# in-plane major axis IS the reported diameter.  For the arch (transverse) an
# axial cut is oblique and its major axis over-reads — so when a component's
# axial cross-section is elongated (oblique arch), we fall back to its minor
# width, which equals the true lumen diameter of an oblique-cut circular tube.
def aorta_axial_diameters(mask: np.ndarray, spacing, roles: AxisRoles,
                          min_area_mm2: float = 40.0, elong_thresh: float = 1.5):
    """Per-axial-component transverse diameters (mm).  Returns a list of
    ``(si_index, diameter_mm, ap_coord, area_mm2)`` — one per aorta cross-section
    in each axial slice — using the reported max-transverse convention with an
    obliquity guard."""
    m = _as_bool(mask)
    sp = _spacing_arr(spacing)
    si = roles.si_axis
    inplane = [a for a in range(3) if a != si]
    insp = np.array([sp[inplane[0]], sp[inplane[1]]])
    px_area = float(insp.prod())
    ap_axis, ap_sign = roles.toward("A")
    out = []
    for k in range(m.shape[si]):
        sl = [slice(None)] * 3
        sl[si] = k
        slab = np.asarray(m[tuple(sl)])
        if not slab.any():
            continue
        lab, n = ndi.label(slab)
        for lab_id in range(1, n + 1):
            comp = lab == lab_id
            area = float(comp.sum()) * px_area
            if area < min_area_mm2:
                continue
            pts = np.argwhere(comp).astype(float) * insp[None, :]
            long_mm, short_mm = _feret_2d(pts)
            if short_mm <= 0:
                continue
            d = long_mm if (long_mm / short_mm) <= elong_thresh else short_mm
            # AP coord of the component centroid (for station attribution); the
            # in-plane axes are (inplane[0], inplane[1]); map back to the AP axis.
            centroid_vox = np.argwhere(comp).mean(0)  # 2D
            if ap_axis == inplane[0]:
                ap = centroid_vox[0] * sp[ap_axis] * ap_sign
            elif ap_axis == inplane[1]:
                ap = centroid_vox[1] * sp[ap_axis] * ap_sign
            else:  # ap axis is the slice axis (unusual) -> use slice index
                ap = k * sp[si]
            out.append((k, float(d), float(ap), area))
    return out


# --------------------------------------------------------------------------- #
# station partition
# --------------------------------------------------------------------------- #
def _station_labels(cl: np.ndarray, roles: AxisRoles, arch_band_mm: float = 20.0,
                    spacing=(1, 1, 1)) -> np.ndarray:
    """Label each centerline voxel: 0 ascending, 1 arch, 2 descending."""
    sp = _spacing_arr(spacing)
    si_axis, si_sign = roles.toward("S")
    ap_axis, ap_sign = roles.toward("A")
    si = cl[:, si_axis].astype(float) * sp[si_axis] * si_sign  # larger = more superior
    ap = cl[:, ap_axis].astype(float) * sp[ap_axis] * ap_sign  # larger = more anterior
    apex = si.max()
    ap_mid = np.median(ap)
    labels = np.full(len(cl), 2)          # default descending
    anterior = ap >= ap_mid
    labels[anterior] = 0                  # ascending (anterior column)
    labels[(apex - si) <= arch_band_mm] = 1  # arch = top band (overrides)
    return labels


def aorta_stations(mask: np.ndarray, spacing, roles: Optional[AxisRoles] = None,
                   method: str = "inscribed") -> dict:
    """Per-station aorta diameter (mm).

    ``method='inscribed'`` (default): 2*EDT at the medial ridge = the max
    inscribed-sphere caliber.  Validated on real TotalSegmentator aortas vs
    CT-RATE report GT (34-39 mm vs GT 37-41 mm, ~4 mm) and robust to the arch
    obliquity + merged-axial-blob artefacts that make ``'axial'`` over-read by
    15-25 mm.  ``method='axial'``: max transverse diameter on axial slices (the
    textbook convention, but over-reads on real masks — kept for reference).
    ``method='cross_section'``: perpendicular-plane max-Feret (unreliable on real
    aortas — the centerline plane sampling degenerates; do not use).

    Returns ``{max_diameter_mm, mean_diameter_mm, stations:{ascending,arch,
    descending}, n, method}``.
    """
    # bbox-crop up front: every output (max/mean diameter, the S/A-relative
    # station partition, axial arch-band) is position-invariant, so cropping a
    # tiny vessel out of a large recon is exact and ~1000x faster (engine.crop_to_bbox).
    m, _sl = crop_to_bbox(_as_bool(mask), pad=1)
    if method == "axial":
        if roles is None:
            raise ValueError("method='axial' needs roles (anatomical axes)")
        recs = aorta_axial_diameters(m, spacing, roles)
        if not recs:
            return dict(method=method, n=0, max_diameter_mm=0.0,
                        mean_diameter_mm=0.0, stations={})
        si_idx = np.array([r[0] for r in recs], float)
        diam = np.array([r[1] for r in recs], float)
        ap = np.array([r[2] for r in recs], float)
        si_sign = roles.toward("S")[1]
        si_phys = si_idx * _spacing_arr(spacing)[roles.si_axis] * si_sign
        out = dict(method=method, n=int(len(diam)),
                   max_diameter_mm=float(diam.max()),
                   mean_diameter_mm=float(diam.mean()), stations={})
        # arch = top band in S; ascending = anterior below arch; descending = posterior
        apex = si_phys.max()
        arch = (apex - si_phys) <= 20.0
        anterior = ap >= np.median(ap)
        labels = np.where(arch, 1, np.where(anterior, 0, 2))
        for k, name in {0: "ascending", 1: "arch", 2: "descending"}.items():
            sel = labels == k
            out["stations"][name] = float(diam[sel].max()) if sel.any() else None
        return out

    if method == "cross_section":
        cl, longd, shortd = cross_section_diameters(m, spacing)
        diam = longd  # reported max-transverse convention
    else:
        cl, diam = inscribed_diameters(m, spacing)
    out = dict(method=method, n=int(len(cl)),
               max_diameter_mm=float(diam.max()) if len(diam) else 0.0,
               mean_diameter_mm=float(diam.mean()) if len(diam) else 0.0,
               stations={})
    # station partition needs one diameter per centerline voxel; cross_section
    # can early-return a short cl with an EMPTY diam (degenerate <3-voxel ridge),
    # so require alignment before indexing diam by the centerline labels.
    if roles is not None and len(cl) and len(cl) == len(diam):
        labels = _station_labels(cl, roles, spacing=spacing)
        for k, name in {0: "ascending", 1: "arch", 2: "descending"}.items():
            sel = labels == k
            out["stations"][name] = float(diam[sel].max()) if sel.any() else None
    return out


__all__ = ["centerline_voxels", "inscribed_diameters", "cross_section_diameters",
           "aorta_stations"]
