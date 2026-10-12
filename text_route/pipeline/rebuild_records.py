"""Rebuild symbolic worksheet records with every NIfTI (masks AND CT) read in ONE orientation (closest canonical, RAS).

Bug fixed: measurect_io.load_mask / load_ct_hu keep each file's on-disk axis order, and the geometry code mixes arrays
by INDEX. In the CT-RATE vista mask set the LUNA16 nodule mask is RAS while the CT, lobe and effusion masks are LPS
(same shape), so position.position_of() intersects a nodule with the lobes at its mirror image (L<->R and A<->P),
and nodule_char samples HU at the mirrored spot. Reorienting every file on load makes all arrays share one grid.
Nothing else changes: this runs report_writer/record.py's own main() with the two loaders swapped.

    <eval venv python> rebuild_records.py --manifest <manifest.csv> --out <new records dir> [record.py args ...]
"""
import os
import sys

import nibabel as nib
import numpy as np

RW = "/workspace/code/text_route/report_writer"
MB = "/workspace/code/shared/segmentation_toolbox"
sys.path[:0] = [MB, RW]
import measurect_io as mio  # noqa: E402
from geometry.orientation import roles_from_affine  # noqa: E402

_orig_ct = mio.load_ct_hu
_REF = {}          # per worker process: canonical CT grid of the volume being built (shape, affine)


def _to_ref(img):
    """canonical orientation; if the grid still differs from the CT's (e.g. a mask written on a resampled
    grid), nearest-neighbour resample it onto the CT grid so index-space geometry stays valid."""
    img = nib.as_closest_canonical(img)
    ref = _REF.get("grid")
    if ref is not None and (img.shape[:3] != ref[0] or not np.allclose(img.affine, ref[1], atol=1e-3)):
        from nibabel.processing import resample_from_to
        img = resample_from_to(img, ref, order=0)
        _REF["n_resampled"] = _REF.get("n_resampled", 0) + 1
    return img


# Lobe fallback: most CT-RATE TRAIN mask dirs lack the split lung_*_lobe_* files (only ~13% have them), so the old
# train worksheets had nodule lobes for ~4% of nodules and effusions split at the image centre. When a split lobe file is
# missing, read that lobe from the scan's VISTA multilabel instead (same VISTA model the split files come from).
VISTA_ID = {"lung_upper_lobe_left": 28, "lung_lower_lobe_left": 29, "lung_upper_lobe_right": 30,
            "lung_middle_lobe_right": 31, "lung_lower_lobe_right": 32}
ML_ROOTS = {"ct_rate_train": "/workspace/data/ct_rate/vista_multilabels/ct_rate_train",
            "ct_rate_val": "/workspace/data/ct_rate/vista_multilabels/ct_rate_val"}
_orig_path = mio.ts_mask_path
_orig_isfile = os.path.isfile


def _multilabel(mask_dir):
    stem = os.path.basename(os.path.normpath(mask_dir))
    for key, root in ML_ROOTS.items():
        if f"/{key}/" in f"{mask_dir}/":
            p = os.path.join(root, stem, f"{stem}_trans.nii.gz")
            return p if _orig_isfile(p) else None
    return None


def ts_mask_path(mask_dir, roi):
    p = _orig_path(mask_dir, roi)
    if roi in VISTA_ID and not _orig_isfile(p):
        ml = _multilabel(mask_dir)
        if ml:
            _REF["n_ml_lobes"] = _REF.get("n_ml_lobes", 0) + 1
            return f"{ml}#{VISTA_ID[roi]}"
    return p


def _isfile(p):
    p = str(p)
    return _orig_isfile(p.split("#", 1)[0]) if p.endswith(tuple(f"#{i}" for i in VISTA_ID.values())) else _orig_isfile(p)


def load_mask(path, label=None):
    path = str(path)
    if "#" in path and path.rsplit("#", 1)[1].isdigit():
        path, lab = path.rsplit("#", 1)
        key = ("ml", path)
        if key not in _REF:                       # one multilabel load per scan
            _REF[key] = _to_ref(nib.load(path))
        img = _REF[key]
        arr = np.asarray(img.dataobj) == int(lab)
        return mio.LoadedMask(mask=arr, spacing=tuple(float(z) for z in img.header.get_zooms()[:3]),
                              roles=roles_from_affine(img.affine), affine=np.asarray(img.affine))
    img = _to_ref(nib.load(path))
    arr = np.asarray(img.dataobj)
    mask = (arr == label) if label is not None else (arr != 0)
    return mio.LoadedMask(mask=mask.astype(bool), spacing=tuple(float(z) for z in img.header.get_zooms()[:3]),
                          roles=roles_from_affine(img.affine), affine=np.asarray(img.affine))


def load_ct_hu(path, clip=(-1024.0, 3071.0), guard=True):
    img = nib.as_closest_canonical(nib.load(str(path)))
    hu = np.asarray(img.get_fdata(dtype=np.float32))
    if guard:
        med = float(np.median(hu))
        if med < -1100 or med > 500:
            import warnings
            warnings.warn(f"{os.path.basename(str(path))}: implausible median HU {med:.0f}")
    return np.clip(hu, clip[0], clip[1]) if clip is not None else hu


mio.load_mask = load_mask
mio.load_ct_hu = load_ct_hu
mio.ts_mask_path = ts_mask_path
os.path.isfile = _isfile

import record  # noqa: E402

_build = record.build_record


def build_record(volume, mask_dir, colipri, *, ct_path=None, **kw):
    """set the volume's reference grid (canonical CT header) before any mask is read"""
    _REF.clear()
    if ct_path and os.path.exists(ct_path):
        ct = nib.load(ct_path)                                  # header only: canonical grid of the CT
        ornt = nib.orientations.io_orientation(ct.affine)
        shape = tuple(int(ct.shape[int(i)]) for i in ornt[:, 0])
        aff = ct.affine @ nib.orientations.inv_ornt_aff(ornt, ct.shape[:3])
        _REF["grid"] = (shape, aff)
    return _build(volume, mask_dir, colipri, ct_path=ct_path, **kw)


record.build_record = build_record


def _skip_existing_manifest():
    """resume: drop manifest rows whose record already exists in --out (record.py itself rewrites everything)"""
    import csv
    import tempfile
    a = sys.argv
    if "--manifest" not in a or "--out" not in a:
        return
    mi, out = a.index("--manifest") + 1, a[a.index("--out") + 1]
    if not os.path.isdir(out):
        return
    done = {f[:-5] for f in os.listdir(out) if f.endswith(".json")}
    rows = list(csv.DictReader(open(a[mi], newline="")))
    keep = [r for r in rows if r["VolumeName"].replace(".nii.gz", "") not in done]
    if len(keep) == len(rows):
        return
    tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
    w = csv.DictWriter(tmp, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(keep); tmp.close()
    print(f"[rebuild] resume: {len(rows) - len(keep)} records exist, building {len(keep)}", flush=True)
    a[mi] = tmp.name


if __name__ == "__main__":
    _skip_existing_manifest()
    record.main()
