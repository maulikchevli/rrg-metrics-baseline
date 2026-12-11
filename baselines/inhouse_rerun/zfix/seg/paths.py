"""Where the orientation-corrected in-house TEST-cohort segmentations live (interface shared by the zfix components).

Owned by the zfix segmentation component (zfix/seg/); imaging (zfix/imaging/) and symbolic (zfix/symbolic/) read through
these functions only, so the layout can change in one place. All roots hold in-house image-derived data and therefore sit
under the restricted derived tree (or the VISTA label dirs on /workspace/data).

    from inhouse_rerun.zfix.seg import paths as ZP      # with baselines/ on sys.path
    ZP.vista_label(acc)    -> Path   VISTA multilabel (corrected header for flip_z=1; inhouse_rerun/vista_labels.py)
    ZP.lung_mask_dir(acc)  -> Path   effusion + nodule masks re-made on orientation-corrected input; SAME file names as the
                                     old /workspace/data/inhouse/<acc>/ tree, so old consumers only swap the root
    ZP.split_dir(acc)      -> Path   per-organ split of the VISTA label (the layout text_route/pipeline/rebuild_records.py reads)
    ZP.complete(acc)       -> bool   all four files of LUNG_MASK_FILES exist in lung_mask_dir(acc) (job zfix_seg.sanity
                                     is the gate that they are final and plausible; depend on it, not on this)

Every mask here sits on the voxel grid of the in-house NIfTI with the CORRECTED affine (inhouse_rerun/orient.load):
combine masks only with images loaded through orient.load, never with the raw header. Grids, as in the old tree
(zfix/seg/README.md): pleural/pericardial_effusion.nii.gz = uint8 0/1 on a 1.5 mm grid in the NIfTI's own axis order
(nnU-Net write_seg); lung_nodules.nii.gz = uint8 labels (label i = detections[seg_label i]) on the native grid
reoriented to RAS; luna_detections.json = boxes/scores in that RAS voxel frame.
"""
from __future__ import annotations

import os
from pathlib import Path

DERIVED = Path(os.environ.get("IM_DERIVED", "/workspace/data/inhouse/derived_inhouse_rerun"))
ROOT = Path(os.environ.get("ZFIX_SEG_ROOT", DERIVED / "zfix_seg"))
LUNG_MASKS = ROOT / "lung_masks"
SPLIT = ROOT / "mask_split"

EFFUSION_FILES = ("pleural_effusion.nii.gz", "pericardial_effusion.nii.gz")      # run_effusion_fast.py LABELS 2, 3
NODULE_MASK = "lung_nodules.nii.gz"                                              # inhouse_seg_env.sh NODULE_MASK_NAME
NODULE_JSON = "luna_detections.json"                                             # inhouse_seg_env.sh NODULE_JSON_NAME
LUNG_MASK_FILES = EFFUSION_FILES + (NODULE_MASK, NODULE_JSON)


def _acc(v: str) -> str:
    from inhouse_rerun import orient
    return orient.accnr_of(v)


def vista_label(volume: str) -> Path:
    from inhouse_rerun import vista_labels as VL
    return VL.label_path(volume)


def lung_mask_dir(volume: str) -> Path:
    return LUNG_MASKS / _acc(volume)


def split_dir(volume: str) -> Path:
    return SPLIT / _acc(volume)


def complete(volume: str) -> bool:
    d = lung_mask_dir(volume)
    return all((d / f).is_file() for f in LUNG_MASK_FILES)
