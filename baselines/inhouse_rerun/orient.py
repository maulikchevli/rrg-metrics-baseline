"""Anatomically correct orientation for the in-house ("inhouse" cohort) NIfTIs, shared by every in-house runner here.

Why: the in-house NIfTIs whose header says L,P,I (about 83%) look like they really store slices inferior -> superior (VISTA
organ positions; check with orientation_check.py). Reorienting them by the header would feed models upside-down scans.
The decision per volume lives in one table, so every runner applies the same rule and the rule can change in one place:

    runs/external_baselines/inhouse_rerun/orientation/zfix.tsv     columns: accnr, flip_z (0/1), source

flip_z = 1 means: the header's third axis points the wrong way, so its direction column is negated (voxel data and the
world position of slice 0 stay as they are). After that, ordinary affine-based reorientation (nibabel as_reoriented,
MONAI Orientationd, torchio ToOrientation) gives the same anatomical layout as for CT-RATE.

    from inhouse_rerun import orient            # with baselines/ on sys.path
    img = orient.load(path, accnr)                # nibabel image, header corrected when the table says so
    aff = orient.fix_affine(affine, accnr)        # same correction for an affine you already have (RAS/nibabel convention)
    orient.flip_z(accnr) -> bool

A missing table or a volume missing from it raises: no runner may silently fall back to the raw header.
"""
from __future__ import annotations

import csv
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TABLE = Path(os.environ.get("INHOUSE_ZFIX_TABLE", REPO / "runs/external_baselines/inhouse_rerun/orientation/zfix.tsv"))


def accnr_of(volume_name: str) -> str:
    """'<accnr>.nii.gz' -> '<accnr>' (accnrs may start with '-' or '_')."""
    name = Path(str(volume_name)).name
    return name[:-7] if name.endswith(".nii.gz") else name[:-4] if name.endswith(".nii") else name


@lru_cache(maxsize=1)
def _table() -> dict[str, bool]:
    if not TABLE.is_file():
        raise FileNotFoundError(f"in-house orientation table missing: {TABLE} (build it with make_zfix.py)")
    with open(TABLE, newline="", encoding="utf-8") as f:
        return {r["accnr"]: r["flip_z"].strip() == "1" for r in csv.DictReader(f, delimiter="\t")}


def flip_z(volume: str) -> bool:
    acc = accnr_of(volume)
    t = _table()
    if acc not in t:
        raise KeyError(f"{acc} not in {TABLE}")
    return t[acc]


def fix_affine(affine, volume: str) -> np.ndarray:
    """Negate the direction (third) column of a 4x4 voxel->world affine if the table says the header's z is wrong.
    Works for RAS (nibabel) and LPS (ITK) affines alike, since only the column's sign changes."""
    a = np.array(affine, dtype=np.float64, copy=True)
    if flip_z(volume):
        a[:3, 2] *= -1.0
    return a


def load(path, volume: str | None = None):
    """nibabel.load with the corrected affine (sform and qform both set). volume defaults to the file name."""
    import nibabel as nib
    img = nib.load(str(path))
    vol = volume or Path(str(path)).name
    if not flip_z(vol):
        return img
    aff = fix_affine(img.affine, vol)
    hdr = img.header.copy()
    out = nib.Nifti1Image(img.dataobj, aff, hdr)
    out.set_sform(aff, code=max(int(hdr["sform_code"]), 1))
    out.set_qform(aff, code=max(int(hdr["qform_code"]), 1))
    return out
