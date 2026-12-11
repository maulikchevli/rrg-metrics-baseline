"""Expected output grids of the two runners (from the NIfTI header alone) and the per-volume output validation.

Both runners reorient the image they read with img.as_reoriented(io_orientation(img.affine)). With the zfix hook the
image carries the CORRECTED affine (orient.fix_affine), so:
  lung_nodules.nii.gz      native voxel size, RAS-reoriented grid of the corrected image (run_nodule_fast write_outputs:
                           Nifti1Image(mask, reo_aff)), uint8, labels 0..n_segmented.
  *_effusion.nii.gz        1.5 mm grid: rescale_affine(reo affine, reo shape, 1.5, round(n * spacing / 1.5)) in RAS,
                           then nnU-Net NibabelIOWithReorient.write_seg puts it back into the corrected image's own axis
                           order; uint8 (write_seg: uint8 when max < 255), values 0/1.
With the raw header instead of the corrected one (what the old masks did) the same formulas give the OLD grids: the smoke
uses that to check the old masks' grid against the uncorrected formula and the new ones against the corrected formula.
The formulas mirror nibabel's as_reoriented (affine @ inv_ornt_aff) and are cross-checked against the runners' real
writers in tests/test_seg_orientation.py.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import paths as ZP
from . import recipe

ATOL_MM = 1e-3


def ras_grid(shape, affine):
    """(shape, affine) of img.as_reoriented(io_orientation(affine)), header only."""
    import numpy as np
    from nibabel.orientations import inv_ornt_aff, io_orientation
    shape = tuple(int(s) for s in shape[:3])
    ornt = io_orientation(affine)
    shp = tuple(shape[int(ax)] for ax in ornt[:, 0])
    return shp, np.asarray(affine, dtype=np.float64) @ inv_ornt_aff(ornt, shape)


def nodule_grid(shape, affine):
    return ras_grid(shape, affine)


def effusion_grid(shape, affine, pre_mm=recipe.EFF_PRE_MM):
    """run_effusion_fast.write_masks + nnU-Net write_seg, header only."""
    import numpy as np
    from nibabel.affines import rescale_affine, voxel_sizes
    from nibabel.orientations import axcodes2ornt, inv_ornt_aff, io_orientation, ornt_transform
    rshape, raff = ras_grid(shape, affine)
    sp_xyz = [float(z) for z in voxel_sizes(raff)]
    nat = [rshape[2], rshape[1], rshape[0]]                       # data = reo.transpose(2, 1, 0): (Z, Y, X)
    sp = sp_xyz[::-1]
    newsh = [max(1, int(round(nat[k] * sp[k] / pre_mm))) for k in range(3)]
    new_reo = rescale_affine(raff, [nat[2], nat[1], nat[0]], [pre_mm] * 3, [newsh[2], newsh[1], newsh[0]])
    shp_xyz = (newsh[2], newsh[1], newsh[0])
    from_canonical = ornt_transform(axcodes2ornt("RAS"), io_orientation(affine))
    final_shape = tuple(int(shp_xyz[int(ax)]) for ax in from_canonical[:, 0])
    return final_shape, np.asarray(new_reo) @ inv_ornt_aff(from_canonical, shp_xyz)


def expected(kind, shape, affine):
    return effusion_grid(shape, affine) if kind == "eff" else nodule_grid(shape, affine)


def same_grid(img, shape, affine, atol=ATOL_MM):
    import numpy as np
    return tuple(img.shape[:3]) == tuple(shape) and np.allclose(img.affine, affine, atol=atol)


def files(kind):
    return list(ZP.EFFUSION_FILES) if kind == "eff" else [ZP.NODULE_MASK, ZP.NODULE_JSON]


def complete(kind, mask_dir) -> bool:
    d = Path(mask_dir)
    return all((d / f).is_file() for f in files(kind))


def validate(kind, mask_dir, volume, nifti, full=True, ref=None):
    """-> (ok, message, info). ref = the corrected image header (orient.load(nifti, volume)); full=True decompresses
    every array (catches truncation, wrong dtype / values)."""
    import nibabel as nib
    import numpy as np
    from inhouse_rerun import orient
    d = Path(mask_dir)
    info = {}
    try:
        ref = ref if ref is not None else orient.load(nifti, volume)
        shp, aff = expected(kind, ref.shape, ref.affine)
        if kind == "eff":
            for f in ZP.EFFUSION_FILES:
                im = nib.load(str(d / f))
                if not same_grid(im, shp, aff):
                    return False, f"{f}: grid {tuple(im.shape)} / affine not the corrected 1.5 mm grid {shp}", info
                if im.get_data_dtype() != np.uint8:
                    return False, f"{f}: dtype {im.get_data_dtype()} (want uint8)", info
                if full:
                    a = np.asarray(im.dataobj)
                    u = np.unique(a)
                    if not set(int(x) for x in u) <= {0, 1}:
                        return False, f"{f}: values {u[:8].tolist()} (want 0/1)", info
                    info[f[:-7] + "_vox"] = int(a.sum())
            return True, "ok", info
        im = nib.load(str(d / ZP.NODULE_MASK))
        if not same_grid(im, shp, aff):
            return False, f"{ZP.NODULE_MASK}: grid {tuple(im.shape)} / affine not the corrected RAS grid {shp}", info
        if im.get_data_dtype() != np.uint8:
            return False, f"{ZP.NODULE_MASK}: dtype {im.get_data_dtype()} (want uint8)", info
        rec = json.loads((d / ZP.NODULE_JSON).read_text())
        if rec.get("volume") != volume:
            return False, f"{ZP.NODULE_JSON}: volume {rec.get('volume')!r} != {volume!r}", info
        if len(rec.get("detections", [])) != rec.get("n_detections"):
            return False, f"{ZP.NODULE_JSON}: n_detections != len(detections)", info
        if not np.allclose(np.asarray(rec.get("reoriented_affine")), aff, atol=ATOL_MM):
            return False, f"{ZP.NODULE_JSON}: reoriented_affine is not the corrected RAS affine", info
        if list(rec.get("native_ras_shape_xyz", [])) != list(shp):
            return False, f"{ZP.NODULE_JSON}: native_ras_shape_xyz {rec.get('native_ras_shape_xyz')} != {list(shp)}", info
        for k, v in recipe.JSON_KNOBS.items():
            have = rec.get(k)
            if (np.asarray(have, dtype=float).tolist() != np.asarray(v, dtype=float).tolist()
                    if not isinstance(v, str) else have != v):
                return False, f"{ZP.NODULE_JSON}: {k} = {have!r} (recipe {v!r})", info
        info.update(n_detections=int(rec["n_detections"]), n_segmented=int(rec.get("n_segmented", 0)))
        if full:
            a = np.asarray(im.dataobj)
            mx = int(a.max()) if a.size else 0
            if mx > info["n_segmented"]:
                return False, f"{ZP.NODULE_MASK}: label {mx} > n_segmented {info['n_segmented']}", info
            info["nodule_vox"] = int((a > 0).sum())
        return True, "ok", info
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {str(e)[:240]}", info


def tmp_files(kind):
    """The runner's own temp names for this kind (effusion write_masks: <name>.tmp.nii.gz; nodule write_outputs:
    <mask>.tmp.nii.gz and <json>.tmp). Never the other kind's: both kinds write into the same lung_mask_dir(acc), and an
    effusion shard must not delete the temp file a concurrent nodule shard is about to os.replace (or vice versa)."""
    f = files(kind)
    return ([x + ".tmp.nii.gz" for x in f if x.endswith(".nii.gz")] + [x[:-7] + ".tmp.nii.gz" for x in f if x.endswith(".nii.gz")]
            + [x + ".tmp" for x in f if x.endswith(".json")])


def remove_tmp(kind, mask_dir):
    d = Path(mask_dir)
    n = 0
    for f in tmp_files(kind):
        p = d / f
        if p.is_file():
            p.unlink()
            n += 1
    return n


def remove_outputs(kind, mask_dir):
    """Delete this kind's files (and its runner temp leftovers) in one mask dir; never anything else."""
    d = Path(mask_dir)
    n = 0
    for f in files(kind):
        p = d / f
        if p.is_file():
            p.unlink()
            n += 1
    return n + remove_tmp(kind, d)
