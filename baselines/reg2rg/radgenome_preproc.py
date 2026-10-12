"""RadGenome-ChestCT validation preprocessing, replicated on the HU-calibrated CT-RATE NIfTIs.

Reg2RG's official test script (src/test_radgenome.py) does not read CT-RATE volumes; it reads
RadGenome-ChestCT `dataset/valid_preprocessed/*` (+ `valid_region_mask`). Those files were made by
RadGenome's `processed_code/preprocess_ctrate_valid.py::process_file` from the ORIGINAL CT-RATE
release (raw stored values + RescaleIntercept in the metadata CSV, different NIfTI orientation).
This module reproduces that function on the current release (HU, LPS affine) so that the output is
bit-identical to RadGenome's published files (verified, see PREPROCESSING.md / verify_preproc.py):

  official process_file (preprocess_ctrate_valid.py)        here
  -----------------------------------------------------      ---------------------------------------
  l.82 LoadImaged (NibabelReader, float32)                  same
  l.83 AddChanneld                                          EnsureChannelFirstd(channel_dim="no_channel")
                                                            (AddChanneld was removed in MONAI 1.3;
                                                            identical op: prepend a channel axis)
  l.84 Orientationd(axcodes="LPS")                          same, then flip x and y: the original
                                                            release's affine made this transform flip
                                                            x/y relative to today's LPS-coded files
  l.86 CropForegroundd(source_key="image")  [x > 0 on       select_fn = x > RescaleIntercept on HU,
       the raw stored values]                               i.e. exactly raw > 0 (HU = raw + intercept)
  l.108 img = slope * img + intercept                       SKIPPED (sanctioned: files already in HU)
  l.96-99 spacing from the metadata CSV                     same (common.ctrate.metadata_row)
  l.101-118 transpose(2,0,1) -> F.interpolate(trilinear,    same; target grid = RadGenome's grid: if the
       align_corners=False) to int(n*cur/target) at         mask grid (= RadGenome's preprocessed grid)
       1x1x3 mm -> transpose(1,2,0)                         differs from int(n*cur/target), the mask
                                                            grid wins (RadGenome used an older metadata
                                                            ZSpacing for a few volumes)
  l.128-129 save float32 NIfTI, affine = eye(4)             same (written to a temp file that the
                                                            official Reg2RG dataset code then reads)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import monai
import nibabel as nib

TARGET_SPACING = (3.0, 1.0, 1.0)  # (z, x, y) mm; preprocess_ctrate_valid.py:102-104


def spacing_from_metadata(meta):
    """preprocess_ctrate_valid.py:96-99 (same string slicing on the XYSpacing column)."""
    slope = float(meta["RescaleSlope"])
    intercept = float(meta["RescaleIntercept"])
    xy_spacing = float(meta["XYSpacing"][1:][:-2].split(",")[0])
    z_spacing = float(meta["ZSpacing"])
    return slope, intercept, xy_spacing, z_spacing


def _loader(intercept, slope):
    if slope <= 0:
        raise ValueError(f"RescaleSlope {slope} <= 0: raw>0 <-> HU>intercept equivalence does not hold")

    def raw_positive(x):          # == monai is_positive(raw), raw = (HU - intercept) / slope
        return x > intercept

    def flip_xy_like_original_release(d):
        d["image"] = torch.flip(d["image"], dims=(1, 2))
        return d

    T = monai.transforms
    return T.Compose([
        T.LoadImaged(keys=["image"]),
        T.EnsureChannelFirstd(keys=["image"], channel_dim="no_channel"),
        T.Orientationd(axcodes="LPS", keys=["image"]),
        flip_xy_like_original_release,
        T.CropForegroundd(keys=["image"], source_key="image", select_fn=raw_positive),
        T.ToTensord(keys=["image"]),
    ])


def official_target_shape(cropped_zxy, xy_spacing, z_spacing):
    """resize_array() new_shape, preprocess_ctrate_valid.py:58-65 (order z, x, y)."""
    current = (z_spacing, xy_spacing, xy_spacing)
    target = (TARGET_SPACING[0], TARGET_SPACING[1], TARGET_SPACING[2])
    return [int(cropped_zxy[i] * (current[i] / target[i])) for i in range(3)]


def preprocess(path, meta, grid_xyz=None):
    """CT-RATE HU NIfTI -> RadGenome `valid_preprocessed` array (float32, (X, Y, Z), HU).

    grid_xyz: shape of RadGenome's region masks for this volume (their preprocessed grid). If it
    differs from the official formula's shape, it wins (logged in the returned info).
    """
    slope, intercept, xy_spacing, z_spacing = spacing_from_metadata(meta)
    img = _loader(intercept, slope)({"image": str(path)})["image"]
    img = img[0].numpy()                                  # (X, Y, Z) float32, HU (no rescale)
    img = img.transpose(2, 0, 1)                          # l.111
    tensor = torch.tensor(img).unsqueeze(0).unsqueeze(0)  # l.112-113
    cropped = tuple(tensor.shape[2:])
    new_shape = official_target_shape(cropped, xy_spacing, z_spacing)
    info = {"cropped_zxy": list(cropped), "spacing_zxy": [z_spacing, xy_spacing, xy_spacing],
            "official_shape_xyz": [new_shape[1], new_shape[2], new_shape[0]], "grid_override": None}
    if grid_xyz is not None:
        want = [int(grid_xyz[2]), int(grid_xyz[0]), int(grid_xyz[1])]
        if want != new_shape:
            axes = [n for n, a, b in zip("zxy", want, new_shape) if a != b]
            info["grid_override"] = {"axes": axes, "mask_grid_xyz": [want[1], want[2], want[0]]}
            new_shape = want
    out = F.interpolate(tensor, size=new_shape, mode="trilinear", align_corners=False).cpu().numpy()
    out = out[0][0].transpose(1, 2, 0)                    # l.116-117
    info["shape_xyz"] = list(out.shape)
    return out, info


def save_like_radgenome(arr, path):
    """preprocess_ctrate_valid.py:128-129: float32 array, identity affine."""
    nib.save(nib.Nifti1Image(arr, affine=np.eye(4)), str(path))
