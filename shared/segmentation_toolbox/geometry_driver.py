#!/usr/bin/env python3
"""Geometry driver — turn a volume's TotalSegmentator masks into measurement rows.

This is the bridge between the segmentation masks (produced on GPU by the
TotalSegmentator runner) and the deterministic geometry engine.  Each row is a
*correct-by-construction, provenance-tagged* measurement:

    {VolumeName, finding_type, size_mm, laterality, location,
     provenance='mask-geometry', mask_ref, measure_kind, extra}

`finding_type` values match the CT-RATE GT extractor (``extract.py``) so the
provenance-gated scorer can match model measurements to report GT of the same
type.  Every number here has a backing mask, so ``provenance`` is always
``mask-geometry`` — the property the provenance gate enforces.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

import measurect_io as mio
from geometry import aorta as G_aorta
from geometry import effusion as G_eff
from geometry import engine as G

PROVENANCE = "mask-geometry"

# measurement columns (superset of the CT-RATE GT columns + provenance fields)
MEAS_COLUMNS = ["VolumeName", "finding_type", "size_mm", "laterality",
                "location", "provenance", "mask_ref", "measure_kind"]


def _row(volume, ftype, size, mask_ref, kind, laterality="", location="", **extra):
    r = dict(VolumeName=volume, finding_type=ftype, size_mm=round(float(size), 1),
             laterality=laterality, location=location, provenance=PROVENANCE,
             mask_ref=mask_ref, measure_kind=kind)
    r.update(extra)
    return r


# --------------------------------------------------------------------------- #
# lung-anchored hemithorax midline (better L/R split than the geometric centre)
# --------------------------------------------------------------------------- #
def _lung_midline(mask_dir: str, roles) -> Optional[float]:
    """LR-axis index of the midline between the two lungs, from TS lung lobes.
    Returns None if lobe masks are absent (caller falls back to geometric mid)."""
    right_lobes = [l for l in mio.LUNG_LOBES if l.endswith("_right")]
    left_lobes = [l for l in mio.LUNG_LOBES if l.endswith("_left")]
    r_idx, l_idx = [], []
    lr = roles.lr_axis
    for lobes, bucket in ((right_lobes, r_idx), (left_lobes, l_idx)):
        for roi in lobes:
            p = mio.ts_mask_path(mask_dir, roi)
            if os.path.isfile(p):
                m = mio.load_mask(p).mask
                if m.any():
                    coords = np.argwhere(m)[:, lr]
                    bucket.append(float(coords.mean()))
    if r_idx and l_idx:
        return 0.5 * (np.mean(r_idx) + np.mean(l_idx))
    return None


# --------------------------------------------------------------------------- #
# per-ROI measurement
# --------------------------------------------------------------------------- #
# anatomically plausible thoracic-aorta diameter window (mm).  A "station" whose
# inscribed diameter falls outside this is a centerline/partition artefact
# (e.g. a 1.1 mm arch from a degenerate ridge) and is NOT emitted.
_AORTA_MIN_MM, _AORTA_MAX_MM = 15.0, 60.0


def measure_aorta(volume, mask_dir, method="inscribed", per_station=False):
    """Emit the aorta diameter(s) (mm).  ``method='inscribed'`` = the max
    inscribed-sphere caliber (2*EDT), which on REAL TotalSegmentator aortas is
    UNBIASED (+0.3 mm mean vs report GT; the earlier "~4 mm under-read" was
    scatter, not bias) and robust to the arch obliquity that makes ``'axial'``
    over-read by 15-25 mm.

    ``per_station=False`` (default) emits ONE max row — deliberately FAIR versus
    the one-number text baselines (a single measurement per finding).

    ``per_station=True`` emits one row per station (ascending / arch /
    descending).  This is clinically how the aorta is reported AND, when scored
    STATION-AWARE against the report-named station, a genuine ~7 pt within-2 mm
    gain.  It is NOT the default because the shared scorer is station-BLIND
    (matches each GT mention to the nearest of the emitted numbers): with three
    numbers that is three shots at "nearest", which inflates within-2 mm by a
    cardinality effect (station-blind 37 % vs station-aware ~30 %) and is unfair
    to one-number baselines.  See ``_aorta_diag.py`` (station-aware analysis).
    A plausibility floor drops degenerate sub-15 mm / >60 mm "stations"."""
    p = mio.ts_mask_path(mask_dir, "aorta")
    if not os.path.isfile(p):
        return []
    lm = mio.load_mask(p)
    if not lm.mask.any():
        return []
    st = G_aorta.aorta_stations(lm.mask, lm.spacing, lm.roles, method=method)
    rows = []
    if per_station:
        for name, d in st["stations"].items():
            if d and _AORTA_MIN_MM <= d <= _AORTA_MAX_MM:
                rows.append(_row(volume, "aorta", d, "aorta",
                                 f"station_{method}", location=name))
    if not rows and st["max_diameter_mm"] > 0:   # single max (default, or station fallback)
        rows.append(_row(volume, "aorta", st["max_diameter_mm"], "aorta",
                         f"max_{method}"))
    return rows


def measure_effusion(volume, mask_dir, min_ml=5.0):
    rows = []
    roles = None
    p = mio.ts_mask_path(mask_dir, "pleural_effusion")
    if os.path.isfile(p):
        lm = mio.load_mask(p)
        roles = lm.roles
        if lm.mask.any():
            mid = _lung_midline(mask_dir, lm.roles)
            res = G_eff.effusion_thickness(lm.mask, lm.spacing, lm.roles,
                                           midline_index=mid, min_volume_ml=min_ml)
            for side in ("right", "left"):
                if res[f"{side}_mm"] > 0:
                    rows.append(_row(volume, "pleural_effusion", res[f"{side}_mm"],
                                     "pleural_effusion", "thickness_per_hemithorax",
                                     laterality=side, volume_ml=round(res[f"{side}_ml"], 1)))
    # pericardial effusion: single cavity, report the max inscribed thickness
    pp = mio.ts_mask_path(mask_dir, "pericardial_effusion")
    if os.path.isfile(pp):
        lm = mio.load_mask(pp)
        if lm.mask.any() and G.volume_ml(lm.mask, lm.spacing) >= min_ml:
            th, _ = G.thickness(lm.mask, lm.spacing)
            if th > 0:
                rows.append(_row(volume, "pericardial_effusion", th,
                                 "pericardial_effusion", "thickness"))
    return rows


def measure_nodules(volume, mask_dir, min_diam_mm=3.0, min_sphericity=0.0,
                    ct_path=None):
    p = mio.ts_mask_path(mask_dir, "lung_nodules")
    if not os.path.isfile(p):
        return []
    lm = mio.load_mask(p)
    if not lm.mask.any():
        return []
    import position as P
    ctx = P.load_lung_context(mask_dir)   # lobe masks -> anatomical position; None if absent
    # co-registered CT HU -> NLCSP density Type + margin/Spiculation per nodule
    # (correct-by-construction, like size).  Only when a matching CT is supplied.
    hu = None
    if ct_path and os.path.isfile(ct_path):
        h = mio.load_ct_hu(ct_path)
        if h.shape == lm.mask.shape:
            hu = h
    # a nodule of diameter d has volume ~ (pi/6) d^3; filter tiny specks
    min_vol = (np.pi / 6.0) * (min_diam_mm ** 3)
    rows = []
    si = lm.roles.si_axis            # through-plane (axial) axis for the in-plane RECIST convention
    for comp in G.find(lm.mask, lm.spacing, min_volume_mm3=min_vol):
        feret3d = comp.diameter()    # 3D max-Feret chord — detection floor + sphericity + audit only
        if feret3d < min_diam_mm:
            continue
        # REPORTED nodule size = AXIAL long-axis in the nodule's max-area slice (the Fleischner /
        # Lung-RADS convention radiologists actually use), via the SAME in-plane RECIST operator the
        # mass lane uses.  NOT the 3D max-Feret chord, which over-reads the axial long-axis (~+0.8 mm
        # median on LIDC manual gold) and flips the 6/8 mm follow-up band; the 3D chord is retained
        # UNSCORED as ``feret3d_mm`` for transparency/audit.
        rec = comp.recist(plane_axis=si)
        d = rec["long_mm"] or feret3d          # degenerate single-slice object -> 3D-chord fallback
        # sphericity = object volume / volume of the sphere whose diameter is the object 3D long-axis
        # (1 = ball, ->0 = sliver/branchy).  ``min_sphericity`` gates it but is DEFAULT-OFF and UNSAFE
        # in SCREENING: spiculated malignancies also read low sphericity (synthetic spiculated stars
        # 0.07-0.25), so a hard floor preferentially deletes the nodules that matter (r(diam,sph)=-0.51;
        # 74% of >=30mm components cut) — an ANALYSIS KNOB, not a production filter.  Safe FP lever =
        # reclassify >30 mm components to the mass lane (Fleischner).  Kept on the 3D long-axis (feret3d).
        sph = comp.volume_mm3 / ((np.pi / 6.0) * feret3d ** 3) if feret3d > 0 else 0.0
        if min_sphericity > 0 and sph < min_sphericity:
            continue
        pos = P.position_of(comp, ctx) if ctx is not None else {}
        char = {}
        if hu is not None:
            import nodule_char as NC
            char = NC.characterize_nodule(comp, hu)   # type / solid_core / margin
        rows.append(_row(volume, "nodule", d, "lung_nodules", "axial_long",
                         laterality=pos.get("laterality", ""),
                         location=pos.get("lobe", ""),           # NLCSP anatomical location
                         third=pos.get("third", ""),
                         peripheral_central=pos.get("peripheral_central", ""),
                         slice_index=pos.get("slice_index", -1),
                         sphericity=round(sph, 2),
                         short_mm=round(rec["short_mm"], 1),     # axial short-axis (mean-diameter / audit)
                         feret3d_mm=round(feret3d, 1),           # UNSCORED 3D max-Feret (transparency)
                         volume_mm3=round(comp.volume_mm3, 1),
                         **char))
    return rows


def measure_vessels(volume, mask_dir):
    """Great-vessel diameters (pulmonary artery / brachiocephalic trunk / SVC /
    IVC) via the max-inscribed convention.  Delegates to ``measure_extra`` (a thin
    consumer of the aorta inscribed-diameter geometry).  The aorta itself is NOT
    re-measured here — it is emitted by :func:`measure_aorta` — so vessels never
    double-count the aorta.  Returns [] until the TS vessel masks exist."""
    import measure_extra as ME
    return ME.measure_vessels(mask_dir, volume=volume)


def measure_organs(volume, mask_dir, ct_path):
    """Organ-focal cyst / lesion rows (liver / spleen / kidney / adrenal /
    pancreas / gallbladder) from the co-registered CT HU inside each organ mask.
    Delegates to ``organ_lesions.lesion_rows``.  Requires ``ct_path`` (the CT HU
    is the signal); returns [] if it is missing or no organ masks are present.

    One row per detected real finding (largest-first, size/shape-gated inside the
    detector) — this does NOT flood the scorer with per-organ candidates."""
    if not ct_path or not os.path.isfile(ct_path):
        return []
    import organ_lesions as OL
    return OL.lesion_rows(volume, mask_dir, ct_path)


def measure_lymph_nodes(volume, mask_dir):
    """Mediastinal lymph-node short-axis rows from a lymph_nodes mask.  The mask
    (``<mask_dir>/lymph_nodes.nii.gz``) is produced out-of-band by the native
    mediastinal-LN cue (or any LN segmenter); delegates the geometry to
    ``measure_extra.measure_lymph_nodes``.  Returns [] until that mask exists."""
    p = mio.ts_mask_path(mask_dir, "lymph_nodes")
    if not os.path.isfile(p):
        return []
    import measure_extra as ME
    return ME.measure_lymph_nodes(p, volume=volume)


def measure_mass(volume, mask_dir):
    """Mass RECIST rows from a ``<mask_dir>/mass.nii.gz`` mask (produced out-of-band
    by MedSAM2 / a prompt-driven segmenter); delegates to
    ``measure_extra.measure_mass``.  Returns [] until that mask exists."""
    p = mio.ts_mask_path(mask_dir, "mass")
    if not os.path.isfile(p):
        return []
    import measure_extra as ME
    return ME.measure_mass(p, volume=volume)


# VoxTell output stem -> (finding_type, measurement convention).  The mask files
# are written by run_voxtell.py (voxtell venv); measured here (main venv).
VOXTELL_LANES = {
    "lymph_node":       ("lymph_node", "short_axis"),
    "pulmonary_artery": ("pulmonary_artery", "inscribed"),
    "liver_cyst":       ("cyst", "diameter"),
    "kidney_cyst":      ("cyst", "diameter"),
    "liver_lesion":     ("focal_lesion", "recist"),
    "adrenal_lesion":   ("focal_lesion", "recist"),
    "mass":             ("mass", "recist"),
}

# FIX 2026-08-03: VoxTell organ-lesion/cyst lanes invent lesions OUTSIDE the organ
# (focal_lesion emitted 2965 raw vs ~50 GT masses).  Gate each organ lane on its
# matching TotalSegmentator ORGAN mask: a component is only emitted if it overlaps
# the organ (>=_ORGAN_OVERLAP_FRAC of its voxels inside, else its centroid inside).
# Absent organ mask -> keep current behavior (do NOT silently drop).
VOXTELL_ORGAN_MASKS = {
    "liver_cyst":     ["liver"],
    "liver_lesion":   ["liver"],
    "adrenal_lesion": ["adrenal_gland_left", "adrenal_gland_right"],
    "kidney_cyst":    ["kidney_left", "kidney_right"],
}
_ORGAN_OVERLAP_FRAC = 0.50


def _load_organ_union(mask_dir, roi_names):
    """Union of the listed TS organ masks (bool, full array-order), or None if none
    present.  Used to gate VoxTell organ lesions to the correct organ."""
    union = None
    for roi in roi_names:
        p = mio.ts_mask_path(mask_dir, roi)
        if not os.path.isfile(p):
            continue
        m = mio.load_mask(p).mask
        union = m if union is None else (union | m)
    return union


def _component_in_organ(comp, crop_sl, organ_mask, frac=_ORGAN_OVERLAP_FRAC):
    """True if component ``comp`` (measured on the bbox-cropped VoxTell mask, whose
    crop is ``crop_sl``) overlaps ``organ_mask`` (full array-order): >=``frac`` of
    the component's voxels lie inside the organ, or its centroid is inside."""
    # map the component's cropped-frame indices back to the full array frame
    off = np.array([s.start for s in crop_sl]) if crop_sl is not None else np.zeros(3, int)
    idx = np.argwhere(comp.submask)                       # (N,3) in the component bbox
    idx = idx + np.array([s.start for s in comp.bbox]) + off   # -> full VoxTell-mask frame
    shp = organ_mask.shape
    inb = ((idx >= 0) & (idx < np.array(shp))).all(1)
    idx = idx[inb]
    if idx.size == 0:
        return False
    inside = organ_mask[idx[:, 0], idx[:, 1], idx[:, 2]]
    if inside.mean() >= frac:
        return True
    # centroid-inside fallback (cropped-frame centroid -> full frame)
    c = np.round(np.array(comp.centroid_vox) + off).astype(int)
    if ((c >= 0) & (c < np.array(shp))).all():
        return bool(organ_mask[c[0], c[1], c[2]])
    return False


def measure_voxtell(volume, mask_dir, min_mm=5.0):
    """Measure VoxTell frontier masks (``voxtell_<stem>.nii.gz``) with the per-class
    convention: LN -> axial short-axis (per node via find); pulmonary artery ->
    inscribed diameter (whole vessel); cyst -> long-axis diameter; lesion/mass ->
    RECIST long.  Returns [] until the VoxTell masks exist."""
    rows = []
    min_vol = (np.pi / 6.0) * (min_mm ** 3)
    for stem, (ftype, conv) in VOXTELL_LANES.items():
        p = os.path.join(mask_dir, f"voxtell_{stem}.nii.gz")
        if not os.path.isfile(p):
            continue
        lm = mio.load_mask(p)
        if not lm.mask.any():
            continue
        si = lm.roles.si_axis
        ref = f"voxtell_{stem}"
        if conv == "inscribed":
            _cl, d = G_aorta.inscribed_diameters(lm.mask, lm.spacing)   # crops internally
            if len(d) and float(d.max()) >= min_mm:
                rows.append(_row(volume, ftype, float(d.max()), ref, "voxtell_inscribed"))
            continue
        # FIX 2026-08-03: for organ lesion/cyst lanes, gate components on the matching
        # TS organ mask so VoxTell can't invent lesions outside the organ.  Absent
        # organ mask -> organ_mask is None -> no gating (current behavior preserved).
        organ_mask = None
        if stem in VOXTELL_ORGAN_MASKS:
            organ_mask = _load_organ_union(mask_dir, VOXTELL_ORGAN_MASKS[stem])
        # cc3d on the full 1024^3 VoxTell mask is slow; crop to the bbox first —
        # measure_voxtell reads only sizes (short_axis / recist / diameter), all
        # position-invariant, so component sizes are unchanged.
        mask_c, _sl = G.crop_to_bbox(lm.mask, pad=0)
        for comp in G.find(mask_c, lm.spacing, min_volume_mm3=min_vol):
            if organ_mask is not None and not _component_in_organ(comp, _sl, organ_mask):
                continue
            if conv == "short_axis":
                size = comp.short_axis(plane_axis=si); extra = {}
            elif conv == "recist":
                rec = comp.recist(plane_axis=si)
                size, extra = rec["long_mm"], {"short_mm": round(rec["short_mm"], 1)}
            else:  # diameter
                size, extra = comp.diameter(), {}
            if size >= min_mm:
                rows.append(_row(volume, ftype, size, ref, f"voxtell_{conv}",
                                 volume_mm3=round(comp.volume_mm3, 1), **extra))
    return rows


def measure_volume(volume_name: str, mask_dir: str, roi_types=None,
                   aorta_method="inscribed", effusion_min_ml=5.0,
                   nodule_min_mm=3.0, nodule_min_sphericity=0.0, ct_path=None,
                   per_station=False):
    """All mask-backed measurements for one volume.

    ``roi_types`` restricts to a subset of the measurement lanes (default: the
    original three, ``{'aorta','effusion','nodule'}``, so existing callers are
    unchanged).  The broadened vocabulary needed for full report coverage adds:

      * ``'vessel'`` -> great-vessel diameters (pulmonary_artery + great veins),
        via ``measure_extra.measure_vessels`` (aorta excluded — see measure_aorta).
      * ``'organ'``  -> organ-focal cyst / lesion rows, via
        ``organ_lesions.measure_all_organs`` — REQUIRES ``ct_path`` (the CT HU is
        the detection signal).  If ``'organ'`` is requested without ``ct_path``
        the lane is silently skipped (no organ rows), so a caller that lacks the
        CT still gets the mask-only lanes.

    Every emitted row carries ``provenance='mask-geometry'`` and a ``mask_ref``
    (guaranteed by the ``_row`` constructor / the delegate modules)."""
    want = set(roi_types) if roi_types else {"aorta", "effusion", "nodule"}
    rows = []
    if "aorta" in want:
        rows += measure_aorta(volume_name, mask_dir, method=aorta_method,
                              per_station=per_station)
    if "effusion" in want:
        rows += measure_effusion(volume_name, mask_dir, min_ml=effusion_min_ml)
    if "nodule" in want:
        rows += measure_nodules(volume_name, mask_dir, min_diam_mm=nodule_min_mm,
                                min_sphericity=nodule_min_sphericity, ct_path=ct_path)
    if "vessel" in want:
        rows += measure_vessels(volume_name, mask_dir)
    if "organ" in want:
        rows += measure_organs(volume_name, mask_dir, ct_path)
    if "lymph_node" in want:
        rows += measure_lymph_nodes(volume_name, mask_dir)
    if "mass" in want:
        rows += measure_mass(volume_name, mask_dir)
    if "voxtell" in want:
        rows += measure_voxtell(volume_name, mask_dir)
    return rows


__all__ = ["MEAS_COLUMNS", "PROVENANCE", "measure_volume", "measure_aorta",
           "measure_effusion", "measure_nodules", "measure_vessels",
           "measure_organs", "measure_lymph_nodes", "measure_mass",
           "measure_voxtell"]
