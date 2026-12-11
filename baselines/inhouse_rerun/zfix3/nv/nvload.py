"""Orientation-corrected input for the NV-Reason-CT ImageLoader3D (group zfix3_nv). Needs the repo .venv (torch, monai).

The NV extractor (scripts/extract_nvreason_ct_embeddings.py) and the NV mask-weight builder
(scripts/extract_nvreason_ct_anatomical_weights.py) read the in-house NIfTI through the authors' ImageLoader3D, whose
MONAI pipeline is LoadImaged -> EnsureTyped -> Orientationd(LPS) -> Spacingd(2 mm) -> SpatialPadd(192) ->
AnatomySpatialCropd(chest) -> Transposed(0, 3, 2, 1) -> ToTensord. Orientationd reorients by the affine that LoadImaged
read from the header (nibabel; itk is not installed, so MONAI's NibabelReader is the reader and its affine equals
nibabel's img.affine, RAS convention). For the 2,449 L,P,I-header test scans (and their train counterparts) that header z
is wrong, so the stored NV tokens and weights were made upside down.

The fix is ONE step inserted at the very start, without copying any NIfTI: the authors' own LoadImaged instance gets
its class swapped to the subclass below (same instance, same attributes, same reader), which after loading replaces the
MetaTensor affine by orient.fix_affine(affine, accnr) (direction column 3 negated iff the orientation table says
flip_z = 1; voxel data and the world position of voxel 0 unchanged; flip_z = 0 leaves the affine bit-identical). The
accnr comes from the file name MONAI recorded (meta["filename_or_obj"]); a volume missing from the table raises
(orient.py never falls back to the raw header). Everything after it (orientation, resampling, padding, the lung-based
chest crop, transpose, normalisation) is the authors' code on the corrected geometry, i.e. exactly what a CT-RATE-like
upright scan gets. The subclass keeps the name LoadImaged, because the weight builder asserts the op names.

    from nvload import zfix_loader
    loader = zfix_loader()                            # = load_nvreason_ct_loader() with the corrected affine
    loader = zfix_loader(get_transforms=True)         # also patches loader.get_transforms() (weight builder)
    nvload.APPLIED[accnr] -> (flip_z applied, sign of the S component of the corrected axis-3 direction)  (per process)
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch
from monai.transforms import LoadImaged as _MonaiLoadImaged

HERE = Path(__file__).resolve().parent
IM = HERE.parents[1]                                     # .../inhouse_rerun
EB = IM.parent
if str(EB) not in sys.path:
    sys.path.insert(0, str(EB))
from inhouse_rerun import orient  # noqa: E402

EXPECTED_OPS = ["LoadImaged", "EnsureTyped", "Orientationd", "Spacingd", "SpatialPadd", "AnatomySpatialCropd",
                "Transposed", "ToTensord"]                # processor.py ImageLoader3D.get_transforms (pinned revision)
APPLIED: dict = {}


class LoadImaged(_MonaiLoadImaged):
    """MONAI LoadImaged + the in-house z fix of the loaded affine (see the module doc)."""

    def __call__(self, data, reader=None):
        d = super().__call__(data, reader)
        for key in self.keys:
            if key not in d:
                continue
            img = d[key]
            src = img.meta.get("filename_or_obj")
            if not src:
                raise RuntimeError("zfix3_nv: loaded image has no filename_or_obj; cannot look up its orientation")
            acc = orient.accnr_of(str(src))
            fz = orient.flip_z(acc)                     # KeyError outside the table: never the raw header silently
            raw = img.affine.detach().cpu().numpy().astype(np.float64)
            fixed = orient.fix_affine(raw, acc)
            img.affine = torch.as_tensor(fixed, dtype=torch.float64)
            img.meta["original_affine"] = torch.as_tensor(fixed, dtype=torch.float64)   # no raw header left behind
            img.meta["zfix_flip_z"] = int(fz)
            APPLIED[acc] = (int(fz), int(np.sign(fixed[2, 2])) if fixed[2, 2] else 0)
        return d


def swap_load(compose):
    """the authors' Compose with its first op (their LoadImaged instance) switched to the corrected subclass, in place"""
    ops = list(compose.transforms)
    names = [type(t).__name__ for t in ops]
    if names != EXPECTED_OPS:
        raise RuntimeError(f"zfix3_nv: unexpected ImageLoader3D pipeline {names} (pinned revision changed?)")
    if type(ops[0]) is not LoadImaged:
        if type(ops[0]) is not _MonaiLoadImaged:
            raise RuntimeError(f"zfix3_nv: first op is {type(ops[0])}, not monai LoadImaged")
        ops[0].__class__ = LoadImaged
    return compose


def _get_transforms_zfix(self):
    return swap_load(self._zfix_orig_get_transforms())


def zfix_loader(repo_or_path=None, revision=None, get_transforms=False, _load=None):
    """the authors' ImageLoader3D (vlm_rrg.models.vlm_3d.nvreason_encoder.load_nvreason_ct_loader) with the corrected
    LoadImaged. get_transforms=True also patches loader.get_transforms() (the weight builder builds its own op list from
    it); leave it False for a loader that a DataLoader may pickle."""
    if _load is None:
        from vlm_rrg.models.vlm_3d.nvreason_encoder import (NVREASON_CT_REPO, NVREASON_CT_REVISION,
                                                            load_nvreason_ct_loader)
        _load = load_nvreason_ct_loader
        repo_or_path = repo_or_path or NVREASON_CT_REPO
        revision = revision if revision is not None else NVREASON_CT_REVISION
    loader = _load(repo_or_path, revision)
    if getattr(loader, "_zfix", False):
        return loader
    loader.transforms = swap_load(loader.get_transforms())
    if get_transforms:
        loader._zfix_orig_get_transforms = loader.get_transforms
        loader.get_transforms = types.MethodType(_get_transforms_zfix, loader)
    loader._zfix = True
    return loader


def bone_profile_nv(vol, bone_min=0.4):
    """ImageLoader3D output (1, Z, Y, X) or (Z, Y, X) in [-1, 1], axes (S, P, L) after its transpose -> fraction of bone
    voxels (>= 400 HU) per z slice, z increasing = superior (numpy, len Z)"""
    v = vol[0] if vol.dim() == 4 else vol
    return (v >= bone_min).to(torch.float32).mean(dim=(1, 2)).cpu().numpy()


def zcorr(p, t):
    p = np.asarray(p, float) - np.mean(p)
    t = np.asarray(t, float) - np.mean(t)
    n = np.linalg.norm(p) * np.linalg.norm(t)
    return float(p @ t / n) if n > 0 else 0.0


def input_signature_nv(vol, template):
    """-> (r_up, r_flip): bone z-profile of the NV encoder input vs the CT-RATE NV template, as is and z-reversed"""
    p = bone_profile_nv(vol)
    return zcorr(p, template), zcorr(p[::-1], template)
