"""MedARC (4B) on the in-house cohort with every NIfTI reordered to the CT-RATE voxel order L,P,S (from its affine) at load
time. The official loader (sft_dataset_med.py:76, np.asanyarray(nib.load(path).dataobj)) takes the raw third axis as frames
and ignores the affine; CT-RATE files (training data) are stored L,P,S, but 83% of in-house volumes are L,P,I, so the first
in-house run (runs/external_baselines/inhouse/medarc) saw them in reversed slice order (2026-10-12 audit). medarc/infer.py is
otherwise unchanged.    python infer_inhouse_reoriented.py --cohort inhouse --shard i/n --out-dir DIR
"""
import sys
from pathlib import Path

import nibabel as nib
from nibabel import orientations as O

sys.path.insert(0, str(Path(__file__).resolve().parent))
import infer as M  # noqa: E402  (medarc/infer.py; puts baselines/ on sys.path)
from common import ctrate  # noqa: E402

LPS = O.axcodes2ornt(("L", "P", "S"))
_load = nib.load


def load(p, *a, **kw):
    img = _load(p, *a, **kw)
    codes = "".join(O.aff2axcodes(img.affine))
    if codes == "LPS":
        return img
    ctrate.log(f"reorient {Path(str(p)).name}: voxel order {codes} -> LPS")
    return img.as_reoriented(O.ornt_transform(O.io_orientation(img.affine), LPS))


nib.load = load

if __name__ == "__main__":
    sys.exit(M.main())
