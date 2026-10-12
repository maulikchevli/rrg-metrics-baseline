"""Ker-VLJEPA-3B zero-shot on the in-house ("inhouse") test cohort (common/cohort.py, 2,953 volumes): infer.py unchanged,
run with the cohort's volume list and NIfTI paths and its own out dir (runs/external_baselines/inhouse/ker_vljepa_3b).

Orientation: the official pipeline slices the raw array (vol[:, :, i]) without reorienting, so the model only ever saw
the voxel order of the CT-RATE files on disk, which is L,P,S (nibabel axcodes; checked on CT-RATE validation files).
The in-house NIfTIs carry their native LPS affine (int16 HU, inhouse_seg/npz_or_dicom_to_nifti.py), so every volume is
reordered to L,P,S from its affine before the official preprocessing (a no-op for volumes already stored as L,P,S;
other orders are logged). HU: the files are HU, as on CT-RATE, so nothing is rescaled.
    python infer_inhouse.py --shard i/n --out-dir DIR       (same arguments as infer.py; env as in run.sh / env.sh)
    KER_INHOUSE_MANIFEST=<csv> overrides the cohort manifest (tests only).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import infer as I  # noqa: E402  (puts baselines/ on sys.path)
from common import cohort, ctrate  # noqa: E402

import nibabel as nib  # noqa: E402
from nibabel import orientations as O  # noqa: E402

COHORT = "inhouse"
LPS = O.axcodes2ornt(("L", "P", "S"))
if os.environ.get("KER_INHOUSE_MANIFEST"):
    cohort.MANIFESTS[COHORT] = Path(os.environ["KER_INHOUSE_MANIFEST"])
_load = nib.load


class Reoriented:
    """nib.load(...) result whose get_fdata() is in the CT-RATE voxel order (L,P,S)."""

    def __init__(self, img, name):
        self.img, self.name = img, name

    def get_fdata(self, *a, **kw):
        codes = "".join(O.aff2axcodes(self.img.affine))
        if codes != "LPS":
            ctrate.log(f"reorient {self.name}: voxel order {codes} -> LPS")
        return O.apply_orientation(self.img.get_fdata(*a, **kw),
                                   O.ornt_transform(O.io_orientation(self.img.affine), LPS))


nib.load = lambda p, *a, **kw: Reoriented(_load(p, *a, **kw), Path(str(p)).name)
if os.environ.get("KER_SIZE"):                     # fixed slice size (224 px = what the model was trained on)
    import infer_size  # noqa: E402
    infer_size.apply()
ctrate.resolve_volumes = lambda args: cohort.volumes(COHORT, args)
ctrate.volume_path = lambda v: cohort.path(COHORT, v)
ctrate.results_dir = lambda arm: cohort.results_dir(COHORT, arm)

if __name__ == "__main__":
    sys.exit(I.main())
