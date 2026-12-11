"""Which VISTA-3D multilabel to use for an in-house test volume (shared by Reg2RG, AdaRAG and anything else here).

The original in-house labels (/workspace/data/vista_multilabels/inhouse_test) were made on header-oriented input. For volumes
whose header z is wrong (orient.flip_z == 1) VISTA saw the scan upside down: lobes swapped, organs under-segmented. Those
volumes were re-segmented by vista_zfix.py on orientation-corrected input ("vista_zfix"); the new labels are stored in the
ORIGINAL NIfTI voxel grid with the CORRECTED header (affine == orient.fix_affine(image affine)). Volumes with flip_z == 0
keep their original label (same grid and header as the NIfTI), unless vista_zfix.py plan found it missing or on a
different grid, in which case it was re-segmented as well.

The per-volume decision is written by `vista_zfix.py plan` to <index> (TSV: accnr, VolumeName, nifti_path, flip_z, source,
reason) together with the sha256 of the orientation table it was built from. label_path() refuses a stale index (the
table changed since) and never falls back silently.

    from inhouse_rerun import vista_labels as VL        # with baselines/ on sys.path
    VL.label_path("<accnr>" or "<accnr>.nii.gz") -> Path
    VL.check_grid(label_img, image_img)                     # raises unless same shape and affine (atol 1e-3 mm)

Label values: VISTA ids 1..132 (everything mode never emits 2,16,18,20,21,23-27,128-132), 0 background, 255 = the bundle's
NaN fill (treat as background). Env overrides (tests): VISTA_ORIG_DIR, VISTA_ZFIX_DIR, VISTA_ZFIX_INDEX.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

try:
    from . import orient
except ImportError:  # imported as a top-level module (inhouse_rerun/ on sys.path)
    import orient  # type: ignore

REPO = Path(__file__).resolve().parents[2]
ORIG_DIR = Path(os.environ.get("VISTA_ORIG_DIR", "/workspace/data/vista_multilabels/inhouse_test"))
ZFIX_DIR = Path(os.environ.get("VISTA_ZFIX_DIR", "/workspace/data/vista_multilabels/inhouse_test_zfix"))
INDEX = Path(os.environ.get("VISTA_ZFIX_INDEX", REPO / "runs/external_baselines/inhouse_rerun/vista_zfix/index.tsv"))
NAN_FILL = 255
ATOL_MM = 1e-3


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def meta_path(index: Path = None) -> Path:
    index = Path(index or INDEX)
    return index.with_name(index.name[:-4] + ".meta.json") if index.name.endswith(".tsv") else Path(str(index) + ".meta.json")


def file_for(root: Path, acc: str) -> Path:
    return Path(root) / acc / f"{acc}_trans.nii.gz"


def index_is_fresh(index: Path = None) -> bool:
    """True iff the index exists and was built from the current orientation table."""
    index = Path(index or INDEX)
    m = meta_path(index)
    if not (index.is_file() and m.is_file() and orient.TABLE.is_file()):
        return False
    try:
        return json.loads(m.read_text())["zfix_sha256"] == sha256_file(orient.TABLE)
    except (KeyError, ValueError):
        return False


@lru_cache(maxsize=1)
def _index() -> dict:
    if not INDEX.is_file():
        raise FileNotFoundError(f"VISTA label index missing: {INDEX} (built by `vista_zfix.py plan`)")
    if not index_is_fresh(INDEX):
        raise RuntimeError(f"{INDEX} is stale: {orient.TABLE} changed after it was built; re-run `vista_zfix.py plan` "
                           f"(and the vista_zfix seg jobs for newly flipped volumes)")
    with open(INDEX, newline="", encoding="utf-8") as f:
        return {r["accnr"]: r for r in csv.DictReader(f, delimiter="\t")}


def row(volume: str) -> dict:
    acc = orient.accnr_of(volume)
    idx = _index()
    if acc not in idx:
        raise KeyError(f"{acc} not in {INDEX}")
    r = idx[acc]
    if (r["flip_z"].strip() == "1") != orient.flip_z(acc):
        raise RuntimeError(f"{acc}: flip_z in {INDEX} != {orient.TABLE}; re-run `vista_zfix.py plan`")
    return r


def source(volume: str) -> str:
    """'zfix' (re-segmented on corrected input) or 'orig' (original in-house label reused)."""
    return row(volume)["source"]


def label_path(volume: str) -> Path:
    acc = orient.accnr_of(volume)
    src = source(volume)
    if src not in ("zfix", "orig"):
        raise FileNotFoundError(f"{acc}: no usable VISTA label ({row(volume)['reason']})")
    return file_for(ZFIX_DIR if src == "zfix" else ORIG_DIR, acc)


def check_grid(label_img, image_img, what: str = "") -> None:
    """The label must sit on the image's voxel grid with the image's (corrected) affine."""
    import numpy as np
    ls, ims = tuple(label_img.shape[:3]), tuple(image_img.shape[:3])
    if ls != ims:
        raise ValueError(f"{what} label shape {ls} != image shape {ims}")
    if not np.allclose(label_img.affine, image_img.affine, atol=ATOL_MM):
        raise ValueError(f"{what} label affine != image affine (corrected):\n{np.round(label_img.affine, 4)}\n"
                         f"vs\n{np.round(image_img.affine, 4)}")


def load_checked(volume: str, image_img):
    """nibabel label image for `volume`, verified against the orientation-corrected image (orient.load(...))."""
    import nibabel as nib
    p = label_path(volume)
    lab = nib.load(str(p))
    check_grid(lab, image_img, what=f"{orient.accnr_of(volume)} ({p})")
    return lab
