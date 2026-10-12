#!/usr/bin/env python3
"""Adapter: VISTA-3D multilabel output -> per-organ TotalSegmentator-named masks.

VISTA-3D (MONAI `nvidia/NV-Segment-CT`) emits ONE argmax multilabel NIfTI where
each voxel holds a VISTA class index. Our MeasureCT geometry reads per-organ
binary masks at `<mask_dir>/<ts_name>.nii.gz` (see measurect_io.ts_mask_path).
This splits the former into the latter, so VISTA drops into the existing pipeline
with no geometry changes.

Crosswalk verified against VISTA's data/jsons/label_dict.json (2026-09): every one
of our 25-subset structures is present in VISTA, INCLUDING thyroid (126), SVC (125)
and the cardiac substructures (pulmonary_vein 119, atrial_appendage 108) that MONAI
wholeBody lacked. pulmonary_artery is NOT in VISTA (it has pulmonary *vein*) -> that
vessel stays on VoxTell, as it already is. Effusion + screening-nodules stay on TS.

    # after VISTA writes multilabel.nii.gz for a volume:
    python vista_adapter.py --vista multilabel.nii.gz --mask-dir <out_dir>
"""
from __future__ import annotations
import argparse, os
import numpy as np
import nibabel as nib

# our TS mask name -> VISTA class index (from label_dict.json)
TS_TO_VISTA = {
    "aorta": 6,
    "brachiocephalic_trunk": 109,
    "superior_vena_cava": 125,
    "inferior_vena_cava": 7,
    "heart": 115,
    "thyroid_gland": 126,
    "lung_upper_lobe_left": 28,
    "lung_lower_lobe_left": 29,
    "lung_upper_lobe_right": 30,
    "lung_middle_lobe_right": 31,
    "lung_lower_lobe_right": 32,
    "liver": 1,
    "spleen": 3,
    "kidney_left": 14,
    "kidney_right": 5,
    "adrenal_gland_left": 9,
    "adrenal_gland_right": 8,
    "pancreas": 4,
    "gallbladder": 10,
    "kidney_cyst_left": 116,
    "kidney_cyst_right": 117,
    "trachea": 57,
    "esophagus": 11,
    "pulmonary_vein": 119,
    "atrial_appendage_left": 108,
}

# bonus classes VISTA provides that TS's `total` did NOT — CANDIDATES for the
# lesion lanes, NOT drop-in replacements. VISTA "lung tumor" is trained on tumors,
# not screening nodules -> validate coverage before trusting; keep TS Dataset913.
VISTA_LESION_EXTRAS = {
    "lung_tumor": 23,
    "hepatic_tumor": 26,
    "pancreatic_tumor": 24,
}


def split_vista_multilabel(vista_path: str, mask_dir: str, mapping=None,
                           extras: bool = False) -> list:
    """Split a VISTA multilabel NIfTI into per-organ binary masks under mask_dir.

    Preserves VISTA's affine/header (geometry measures in physical mm off the
    affine, so this must be exact). Returns [(name, voxel_count), ...].
    """
    mapping = dict(mapping or TS_TO_VISTA)
    if extras:
        mapping.update(VISTA_LESION_EXTRAS)
    img = nib.load(vista_path)
    lab = np.asanyarray(img.dataobj)
    os.makedirs(mask_dir, exist_ok=True)
    written = []
    for name, idx in mapping.items():
        binary = (lab == idx).astype(np.uint8)
        out = nib.Nifti1Image(binary, img.affine, img.header)
        out.set_data_dtype(np.uint8)
        nib.save(out, os.path.join(mask_dir, f"{name}.nii.gz"))
        written.append((name, int(binary.sum())))
    return written


def _selftest():
    """No-GPU sanity check: build a synthetic multilabel, split, verify masks."""
    import tempfile
    lab = np.zeros((20, 20, 20), dtype=np.int16)
    lab[2:6, 2:6, 2:6] = 6      # aorta
    lab[10:14, 10:14, 10:14] = 115  # heart
    lab[0, 0, 0] = 126          # thyroid (1 voxel)
    aff = np.diag([1.5, 1.5, 2.0, 1.0])  # non-trivial spacing to check affine passthrough
    with tempfile.TemporaryDirectory() as d:
        vp = os.path.join(d, "ml.nii.gz")
        nib.save(nib.Nifti1Image(lab, aff), vp)
        md = os.path.join(d, "masks")
        written = dict(split_vista_multilabel(vp, md))
        assert written["aorta"] == 64, written["aorta"]
        assert written["heart"] == 64, written["heart"]
        assert written["thyroid_gland"] == 1, written["thyroid_gland"]
        assert written["spleen"] == 0, written["spleen"]  # absent -> empty mask
        a = nib.load(os.path.join(md, "aorta.nii.gz"))
        assert np.allclose(a.affine, aff), "affine not preserved!"
        assert a.get_data_dtype() == np.uint8, a.get_data_dtype()
        assert int(np.asanyarray(a.dataobj).sum()) == 64
    print("selftest OK: split correct, affine preserved, dtype uint8, absent->empty")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vista", help="VISTA multilabel .nii.gz")
    ap.add_argument("--mask-dir", help="output dir for per-organ masks")
    ap.add_argument("--extras", action="store_true", help="also emit VISTA tumor classes")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        _selftest()
    else:
        rows = split_vista_multilabel(a.vista, a.mask_dir, extras=a.extras)
        nonzero = sum(1 for _, c in rows if c > 0)
        print(f"wrote {len(rows)} masks ({nonzero} non-empty) -> {a.mask_dir}")
