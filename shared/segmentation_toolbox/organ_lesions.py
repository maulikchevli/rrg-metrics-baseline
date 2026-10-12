#!/usr/bin/env python3
"""Focal cyst / lesion detection + measurement INSIDE an abdominal-organ ROI.

MeasureCT needs the FULL measurement vocabulary of a CT-RATE report.  Nodules,
aorta and effusion are handled by dedicated geometry.  This module adds the
*organ-focal* findings that CT-RATE reports cite by their largest diameter or
bidimensional (NxN) size:

    cyst        3.7%   "exophytic cortical cyst of 39 mm"; liver / renal cysts
    lesion      6.4%   "right adrenal gland ... 28x17 mm lesion"; hepatic/renal/
                       adrenal/splenic focal density
    other       9.2%   renal/hepatic/gallbladder focal foci, largest diameter

Unlike the vessel / effusion / nodule lanes there is NO TotalSegmentator label
for "a cyst" — TS gives us the *host organ* (liver, spleen, kidney, adrenal,
pancreas, gallbladder).  So the detector works on the co-registered CT HU inside
the organ mask, with NO new model — pure deterministic image processing:

  * CYST lane (most deterministic): a simple cyst is a compact, round, sharply
    bounded pocket of FLUID density.  On non-contrast chest CT simple fluid is
    ~ -10..+25 HU while liver/spleen/renal parenchyma is ~ +40..+70 HU, so a
    fluid-density connected component inside the organ that is big enough and
    round enough is a cyst.  This is exactly the phrasing in the GT ("One
    hypodense cyst with a size of 14 mm", "A hypodense lesion ... diameter of
    25 mm", "Cortical cysts of approximately 68x44 mm").

  * SOLID-LESION lane (stretch, lower confidence): a focal region whose HU is a
    robust-z outlier against the organ's OWN parenchyma distribution (median /
    MAD), of soft-tissue density and big enough.  Covers hyperdense / hypodense
    solid nodules that are not frank fluid (angiomyolipoma, hepatic lesion).

  * FAT lesion tag: a focal region with HU < -30 (macroscopic fat) is flagged
    ``fat_lesion`` — the adrenal-adenoma signature ("fat-containing lesion").

Each candidate is measured with the SAME locked geometry the rest of MeasureCT
uses:
  * RECIST in the axial plane (``geometry.recist(plane_axis=roles.si_axis)``) ->
    largest diameter ``size_mm`` (=long_mm) and ``dims_mm`` NxN (long x short);
  * ``volume_ml`` and mean HU (``geometry.hu_stats``).

CONFOUNDER (handled honestly, not hidden)
-----------------------------------------
On non-contrast CT the renal COLLECTING SYSTEM (pelvicalyceal urine) and any
unopacified vessel lumen are ALSO fluid density, so a within-kidney hypodensity
can be a cyst OR pelvicalyceal fluid.  We reduce (not eliminate) this:
  * a compactness / fill-ratio filter (a round cyst fills its bounding box far
    better than the branching, elongated collecting system);
  * an optional central-exclusion for the kidneys (drop components whose
    centroid sits in the medial hilar third, where the pelvis lives).
Neither is perfect; the confounder is surfaced in every kidney result via the
``confounder`` field and MUST be revisited when real renal GT + masks exist.

VALIDATION STATUS
-----------------
No real liver / spleen / kidney / adrenal / pancreas TS masks exist yet (the
current 50-volume mask set only carries aorta / heart / lobes / effusion /
nodules).  Every HU threshold and shape filter here is designed against the GT
*phrases* + non-contrast HU physics and unit-tested on SYNTHETIC organs, but the
numbers MUST be validated / tuned against real GT after the TS organ re-run.  See
``REAL_GT_VALIDATION_NOTE`` at the bottom.

Import-light: numpy / scipy / skimage / cc3d + the locked geometry engine.  No
GPU, no model, no network.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage as ndi

import measurect_io as mio
from geometry import engine as G
from geometry.orientation import AxisRoles

try:  # fast 3D connected components; fall back to scipy inside geometry.find anyway
    import cc3d  # type: ignore  # noqa: F401
    _HAVE_CC3D = True
except Exception:  # pragma: no cover
    _HAVE_CC3D = False


# --------------------------------------------------------------------------- #
# tunables (all documented; NON-CONTRAST chest CT)
# --------------------------------------------------------------------------- #
# fluid / simple-cyst HU window.  Simple fluid ~ -10..+25 HU; we widen slightly
# on both ends to tolerate partial-volume + noise without reaching parenchyma
# (~ +40..+70) or fat (< -30).
CYST_HU_LO = -15.0
CYST_HU_HI = 25.0
# macroscopic fat (adrenal adenoma) — clearly below fluid.
FAT_HU_HI = -30.0
# a solid focal region must be at least this HU different (robust z) from the
# organ's own parenchyma, and within soft-tissue-ish density.
SOLID_ROBUST_Z = 3.5
SOLID_HU_LO = 20.0        # below this we treat it as the fluid/cyst lane instead
SOLID_HU_HI = 200.0       # above ~200 HU is calcification/contrast, not a mass here
# geometry gates
MIN_DIAM_MM = 5.0         # GT cysts/lesions start ~2-3 mm but sub-5 mm focal
                          # fluid inside an organ is not reliably separable from
                          # noise; 5 mm is the honest deterministic floor.
MIN_COMPONENT_ML = 0.05   # ~a 4.5 mm sphere; guards single-voxel specks
# shape gate: reject thin / branching structures (collecting system, vessels).
# fill_ratio = component voxels / bounding-box voxels.  A ball ~0.52; a thin
# branching tube is << 0.2.
MIN_FILL_RATIO = 0.30
# erode the organ inward by this many mm to avoid the partial-volume rim (the
# organ-edge voxels are a blur of parenchyma + surrounding fat/fluid and would
# seed spurious fluid components).
ERODE_MM = 3.0
# kidney central (hilar) exclusion: drop fluid components whose centroid lies in
# the medial third toward the spine — that is where the renal pelvis sits.
KIDNEY_HILAR_FRACTION = 1.0 / 3.0
# organ-relative anti-flood guards (review):
#  * a focal finding cannot exceed this fraction of the eroded organ volume
#    (a diffusely fluid/steatotic/mis-segmented organ would otherwise read as one
#     organ-sized "cyst");
#  * a cyst must sit at least this many HU below the organ's parenchyma median
#    (a genuine LOCAL hypodensity, not a noise cluster in the absolute window);
#  * organs that are normally fluid sacs are excluded from the cyst lane wholesale.
_MAX_ORGAN_FRAC = 0.60
_CYST_CONTRAST_MARGIN = 20.0
_FLUID_ORGANS = {"gallbladder"}


# --------------------------------------------------------------------------- #
# result container
# --------------------------------------------------------------------------- #
@dataclass
class OrganLesion:
    organ: str
    kind: str                     # 'cyst' | 'lesion' | 'fat_lesion'
    size_mm: float                # RECIST long axis (largest diameter)
    dims_mm: str                  # "LxS" (long x short) in the max-area axial slice
    long_mm: float
    short_mm: float
    volume_ml: float
    mean_hu: float
    centroid_vox: tuple
    centroid_mm: tuple
    fill_ratio: float
    bbox: tuple = None            # ((z0,z1),(y0,y1),(x0,x1)) voxel box -> MedSAM2 prompt
    confounder: str = ""          # note when a source ambiguity applies
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dict(organ=self.organ, kind=self.kind,
                    size_mm=round(self.size_mm, 1), dims_mm=self.dims_mm,
                    long_mm=round(self.long_mm, 1), short_mm=round(self.short_mm, 1),
                    volume_ml=round(self.volume_ml, 2), mean_hu=round(self.mean_hu, 1),
                    centroid_vox=tuple(round(float(x), 1) for x in self.centroid_vox),
                    centroid_mm=tuple(round(float(x), 1) for x in self.centroid_mm),
                    fill_ratio=round(self.fill_ratio, 3), bbox=self.bbox,
                    confounder=self.confounder, **self.extra)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _erode_organ(mask: np.ndarray, spacing: Sequence[float], erode_mm: float) -> np.ndarray:
    """Erode the organ mask inward by ``erode_mm`` (physical) to drop the
    partial-volume rim.  Uses the anisotropic EDT so the margin is isotropic in
    millimetres.  If erosion would empty the mask (a small organ like the adrenal
    or a thin gallbladder wall) we back off to the original mask so we never lose
    the whole ROI."""
    m = mask.astype(bool, copy=False)
    if erode_mm <= 0 or not m.any():
        return m
    edt = ndi.distance_transform_edt(m, sampling=np.asarray(spacing, float))
    eroded = edt >= erode_mm
    return eroded if eroded.any() else m


def _fill_ratio(submask: np.ndarray) -> float:
    n = int(submask.sum())
    if n == 0:
        return 0.0
    return n / float(submask.size)


def _kidney_hilar_reject(centroid_vox, organ_mask, roles: Optional[AxisRoles],
                         organ_name: str) -> bool:
    """True if a component centroid lies in the medial (spine-side) third of a
    KIDNEY along the L-R axis — where the renal pelvis / collecting system lives.
    Only applied to kidneys; needs roles + a lateralised organ name."""
    if roles is None or "kidney" not in organ_name:
        return False
    lr = roles.lr_axis
    coords = np.argwhere(organ_mask)[:, lr]
    lo, hi = float(coords.min()), float(coords.max())
    if hi <= lo:
        return False
    # which LR direction is medial (toward the spine)?  The spine is at the body
    # midline; a LEFT kidney's medial side is toward R, a RIGHT kidney's toward L.
    medial_letter = "R" if organ_name.endswith("_left") else "L"
    med_axis, med_sign = roles.toward(medial_letter)
    c = float(centroid_vox[lr])
    frac = (c - lo) / (hi - lo)          # 0 at min index .. 1 at max index
    # medial third is the third on the medial side
    if med_sign > 0:                      # medial = increasing index
        return frac >= (1.0 - KIDNEY_HILAR_FRACTION)
    return frac <= KIDNEY_HILAR_FRACTION


def _measure_component(submask: np.ndarray, spacing, roles: Optional[AxisRoles]):
    """RECIST long/short (mm) of a component in the axial plane + volume(mL)."""
    plane_axis = roles.si_axis if roles is not None else 0
    r = G.recist(submask, spacing, plane_axis=plane_axis)
    vol_ml = G.volume_ml(submask, spacing)
    return r["long_mm"], r["short_mm"], vol_ml


# --------------------------------------------------------------------------- #
# main detector
# --------------------------------------------------------------------------- #
def detect_organ_lesions(
    organ_mask: np.ndarray,
    hu: np.ndarray,
    spacing: Sequence[float],
    roles: Optional[AxisRoles],
    organ_name: str,
    *,
    erode_mm: float = ERODE_MM,
    min_diam_mm: float = MIN_DIAM_MM,
    min_component_ml: float = MIN_COMPONENT_ML,
    min_fill_ratio: float = MIN_FILL_RATIO,
    cyst_hu: tuple = (CYST_HU_LO, CYST_HU_HI),
    fat_hu_hi: float = FAT_HU_HI,
    solid_robust_z: float = SOLID_ROBUST_Z,
    solid_hu: tuple = (SOLID_HU_LO, SOLID_HU_HI),
    exclude_kidney_hilum: bool = True,
    detect_solid: bool = True,
) -> list[OrganLesion]:
    """Detect + measure focal cyst / lesion / fat lesions inside one organ ROI.

    Parameters
    ----------
    organ_mask : boolean array (array-order, same grid as ``hu``).
    hu         : co-registered CT HU volume (from ``measurect_io.load_ct_hu``).
    spacing    : (s0,s1,s2) mm/voxel aligned to the array axes.
    roles      : anatomical AxisRoles (for the axial RECIST plane + kidney hilum
                 exclusion).  May be None -> axial plane defaults to axis 0 and
                 the kidney confounder rule is skipped.
    organ_name : one of measurect_io.ABDOMINAL_ORGANS (used for confounder rules
                 and the ``organ`` tag on each result).

    Returns a list of :class:`OrganLesion`, largest first.

    Physics / design
    ----------------
    CYST lane: connected components of fluid-density voxels (``cyst_hu``) inside
    the ERODED organ, kept if diameter >= ``min_diam_mm``, volume >=
    ``min_component_ml`` and fill_ratio >= ``min_fill_ratio`` (round/compact ->
    rejects the branching collecting system + vessels).

    FAT lane: components with mean HU < ``fat_hu_hi`` are tagged ``fat_lesion``
    (adrenal adenoma), same shape/size gates.

    SOLID lane (``detect_solid``): the organ parenchyma HU baseline is the robust
    median / MAD over the eroded, non-fluid, non-fat voxels.  A soft-tissue-
    density (``solid_hu``) region whose |robust z| >= ``solid_robust_z`` and that
    passes the size/shape gates is tagged ``lesion`` (lower confidence).
    """
    organ_mask = np.asarray(organ_mask).astype(bool, copy=False)
    hu = np.asarray(hu)
    if organ_mask.shape != hu.shape:
        raise ValueError(f"organ_mask {organ_mask.shape} and hu {hu.shape} shape mismatch")
    if not organ_mask.any():
        return []

    inner = _erode_organ(organ_mask, spacing, erode_mm)
    if not inner.any():
        return []

    lo, hi = float(cyst_hu[0]), float(cyst_hu[1])

    # --- masks for the three lanes --------------------------------------- #
    fluid = inner & (hu >= lo) & (hu <= hi)          # simple-fluid / cyst
    fat = inner & (hu < fat_hu_hi)                     # macroscopic fat

    # parenchyma baseline = eroded voxels that are neither fluid nor fat.
    paren_mask = inner & (hu >= hi) & (hu < solid_hu[1])
    paren_vals = hu[paren_mask]
    if paren_vals.size >= 50:
        paren_med = float(np.median(paren_vals))
        mad = float(np.median(np.abs(paren_vals - paren_med)))
        paren_scale = 1.4826 * mad if mad > 1e-6 else float(paren_vals.std() + 1e-6)
    else:  # organ too small / mask empty of parenchyma -> disable solid lane
        paren_med, paren_scale = None, None

    results: list[OrganLesion] = []

    # organ-relative guards (review: absolute HU windows flood on noisy /
    # fluid-density organs).  A candidate cannot be most of the organ, and a cyst
    # must be a genuine LOCAL hypodensity vs the organ's own parenchyma median —
    # not just a noise cluster in the fluid window.
    voxel_ml = float(np.prod(spacing)) / 1000.0
    organ_vol_ml = float(inner.sum()) * voxel_ml
    max_vol_ml = _MAX_ORGAN_FRAC * organ_vol_ml
    fluid_frac = float(fluid.sum()) / max(int(inner.sum()), 1)
    # a normal gallbladder is a fluid sac, and a diffusely fluid organ (severe
    # steatosis / mis-segmented IVC) has no parenchyma baseline -> disable the
    # cyst lane there entirely rather than emit one organ-sized false cyst.
    cyst_lane_ok = (organ_name not in _FLUID_ORGANS
                    and fluid_frac <= _MAX_ORGAN_FRAC
                    and paren_med is not None)

    def _emit(comp: G.Component, kind: str, mean_hu: float):
        fr = _fill_ratio(comp.submask)
        if fr < min_fill_ratio:
            return
        long_mm, short_mm, vol_ml = _measure_component(comp.submask, spacing, roles)
        if long_mm < min_diam_mm:
            return
        if vol_ml > max_vol_ml:          # spans most of the organ -> not focal
            return
        confounder = ""
        if exclude_kidney_hilum and "kidney" in organ_name:
            if _kidney_hilar_reject(comp.centroid_vox, organ_mask, roles, organ_name):
                return  # medial-hilar fluid: most likely pelvicalyceal, not a cyst
            if kind == "cyst":
                confounder = ("renal fluid density is ambiguous on non-contrast CT "
                              "(cyst vs pelvicalyceal system); compactness-filtered")
        results.append(OrganLesion(
            organ=organ_name, kind=kind, size_mm=long_mm,
            dims_mm=f"{long_mm:.0f}x{short_mm:.0f}", long_mm=long_mm,
            short_mm=short_mm, volume_ml=vol_ml, mean_hu=mean_hu,
            centroid_vox=comp.centroid_vox, centroid_mm=comp.centroid_mm,
            fill_ratio=fr,
            bbox=tuple((int(s.start), int(s.stop)) for s in comp.bbox),
            confounder=confounder,
        ))

    # --- CYST lane ------------------------------------------------------- #
    # require a real LOCAL contrast: the collection mean must sit clearly below
    # the organ parenchyma median (a true cyst on a 50-HU liver reads ~10 HU;
    # a noise cluster near the fluid threshold does not clear this margin).
    if cyst_lane_ok:
        cyst_ceiling = paren_med - _CYST_CONTRAST_MARGIN
        for comp in G.find(fluid, spacing, min_volume_mm3=min_component_ml * 1000.0):
            mean_hu = float(hu[_component_full_index(comp)].mean())
            if mean_hu >= cyst_ceiling:
                continue
            _emit(comp, "cyst", mean_hu)

    # --- FAT lane -------------------------------------------------------- #
    for comp in G.find(fat, spacing, min_volume_mm3=min_component_ml * 1000.0):
        mean_hu = float(hu[_component_full_index(comp)].mean())
        _emit(comp, "fat_lesion", mean_hu)

    # --- SOLID-LESION lane (stretch, lower confidence) ------------------- #
    if detect_solid and paren_med is not None:
        s_lo, s_hi = float(solid_hu[0]), float(solid_hu[1])
        solid_band = inner & (hu >= s_lo) & (hu < s_hi)
        # robust-z outliers vs parenchyma (either hyper- or hypodense within the
        # soft-tissue band).
        with np.errstate(invalid="ignore"):
            z = np.zeros_like(hu, dtype=np.float32)
            z[solid_band] = (hu[solid_band] - paren_med) / paren_scale
        outlier = solid_band & (np.abs(z) >= solid_robust_z)
        for comp in G.find(outlier, spacing, min_volume_mm3=min_component_ml * 1000.0):
            mean_hu = float(hu[_component_full_index(comp)].mean())
            _emit(comp, "lesion", mean_hu)

    results.sort(key=lambda r: r.long_mm, reverse=True)
    return results


def _component_full_index(comp: G.Component):
    """(z,y,x) index tuple into the FULL volume of a Component's set voxels, so
    HU stats use the real intensities (Component.submask is bbox-cropped)."""
    offset = np.array([s.start for s in comp.bbox], dtype=int)
    local = np.argwhere(comp.submask)
    glob = local + offset[None, :]
    return (glob[:, 0], glob[:, 1], glob[:, 2])


# --------------------------------------------------------------------------- #
# convenience loop over the organs present for a volume
# --------------------------------------------------------------------------- #
def measure_all_organs(mask_dir: str, ct_path: str,
                       organs: Sequence[str] = tuple(mio.ABDOMINAL_ORGANS),
                       **kwargs) -> list[dict]:
    """Loop the abdominal-organ ROIs present under ``mask_dir`` and return a flat
    list of lesion dicts (each augmented with ``mask_ref`` = the organ ROI).  The
    CT HU is loaded ONCE and reused across organs.

    Only organs whose ``<mask_dir>/<organ>.nii.gz`` exists are processed; missing
    organs are silently skipped (the TS organ masks may not all be present)."""
    present = [o for o in organs if mio.has_roi(mask_dir, o)]
    if not present:
        return []
    hu = mio.load_ct_hu(ct_path)
    out: list[dict] = []
    for organ in present:
        lm = mio.load_mask(mio.ts_mask_path(mask_dir, organ))
        if lm.mask.shape != hu.shape:
            # organ mask not on the CT grid — skip rather than mis-measure
            continue
        lesions = detect_organ_lesions(lm.mask, hu, lm.spacing, lm.roles, organ,
                                       **kwargs)
        for les in lesions:
            d = les.to_dict()
            d["mask_ref"] = organ
            out.append(d)
    return out


# --------------------------------------------------------------------------- #
# geometry-driver rows (so the provenance scorer can ingest these directly)
# --------------------------------------------------------------------------- #
# Map the detector's ``kind`` to the CT-RATE GT finding_type it should score
# against.  ``fat_lesion`` is a lesion subtype; the scorer's GT type is 'lesion'.
KIND_TO_FINDING_TYPE = {"cyst": "cyst", "lesion": "focal_lesion", "fat_lesion": "focal_lesion"}


def lesion_rows(volume_name: str, mask_dir: str, ct_path: str,
                organs: Sequence[str] = tuple(mio.ABDOMINAL_ORGANS),
                **kwargs) -> list[dict]:
    """Geometry-driver-compatible measurement rows for the organ-lesion lane.

    Row schema matches ``geometry_driver._row``:
      {VolumeName, finding_type, size_mm, laterality, location,
       provenance='mask-geometry', mask_ref, measure_kind, dims_mm, volume_ml,
       mean_hu, confounder}
    ``laterality`` is derived from a lateralised organ name (kidney/adrenal);
    ``location`` = the organ.  ``measure_kind='recist_long'``."""
    rows: list[dict] = []
    for d in measure_all_organs(mask_dir, ct_path, organs=organs, **kwargs):
        organ = d["organ"]
        laterality = ("left" if organ.endswith("_left")
                      else "right" if organ.endswith("_right") else "")
        rows.append(dict(
            VolumeName=volume_name,
            finding_type=KIND_TO_FINDING_TYPE.get(d["kind"], d["kind"]),
            size_mm=round(float(d["size_mm"]), 1),
            laterality=laterality,
            location=organ.replace("_left", "").replace("_right", ""),
            provenance="mask-geometry",
            mask_ref=d["mask_ref"],
            measure_kind="recist_long",
            dims_mm=d["dims_mm"], volume_ml=d["volume_ml"], mean_hu=d["mean_hu"],
            confounder=d["confounder"],
        ))
    return rows


# --------------------------------------------------------------------------- #
# validation note (surfaced to callers + the workflow summary)
# --------------------------------------------------------------------------- #
REAL_GT_VALIDATION_NOTE = (
    "organ_lesions thresholds are SYNTHETIC-VALIDATED ONLY. No real liver / "
    "spleen / kidney / adrenal / pancreas / gallbladder TotalSegmentator masks "
    "exist yet (the current 50-volume set has only aorta/heart/lobes/effusion/"
    "nodules), so the fluid window (-15..25 HU), fat cut (<-30 HU), robust-z "
    "solid threshold (3.5), 5 mm diameter floor and 0.30 fill-ratio gate are "
    "designed against GT phrases + non-contrast HU physics but NOT yet tuned on "
    "real organ masks. After the TS organ re-run: (1) re-fit the cyst HU window "
    "and fill-ratio on real liver/renal cysts; (2) quantify the renal collecting-"
    "system false-positive rate (a within-kidney hypodensity can be pelvicalyceal "
    "fluid, not a cyst) and calibrate the hilar-exclusion / compactness gate; "
    "(3) the solid-lesion lane is a low-confidence stretch and must be checked "
    "for false positives against real parenchyma before it feeds the scorer."
)


__all__ = [
    "OrganLesion", "detect_organ_lesions", "measure_all_organs", "lesion_rows",
    "KIND_TO_FINDING_TYPE", "REAL_GT_VALIDATION_NOTE",
    "CYST_HU_LO", "CYST_HU_HI", "FAT_HU_HI", "MIN_DIAM_MM", "MIN_FILL_RATIO",
    "ERODE_MM",
]


if __name__ == "__main__":  # pragma: no cover
    print(REAL_GT_VALIDATION_NOTE)
