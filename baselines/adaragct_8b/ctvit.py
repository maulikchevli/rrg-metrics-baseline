"""CT-CLIP whole-volume embedding of AdaRAG-CT: max (and mean) over the 24x24x24 CTViT token grid (512-d each).

ct_clip_max = raw max over CTViT(return_encoded_tokens=True) tokens (post-VQ) of CT-CLIP's visual encoder
(clip_visual_encoder.pth, as CT-CHAT): the authors' base train.log prints max 0.8041 and the max-pool of our CT-ViT
features of valid_1000_a_1 reproduces 0.8040695 exactly. The CTViT class comes unchanged from CT-CLIP @ a2a155c
(transformer_maskgit/ctvit.py), imported through a stub package so its heavy __init__ (MaskGIT, T5, trainers) is skipped.

Preprocessing axis (calibration, because the authors' extraction is unreleased; one code path for both cohorts, input =
the L,P,S HU array from volumes.Volume, spacing from its affine == CT-RATE metadata spacing):
  'ctclip'    CT-CLIP scripts/data_inference_nii.py:96-165 == CT-CHAT encode_script.py: clip [-1000,1000] -> (Z,X,Y)
              F.interpolate trilinear to (1.5, 0.75, 0.75) mm (both in-plane axes use the x spacing) -> /1000 ->
              centre crop / pad (value -1) to 480x480x240 -> (1,240,480,480), float64 until the /1000 like the original
  'clipafter' the same with the clip after resampling (ORCA-3DCT ct_preprocess.py ordering, same author)
  'monai'     run_ct_chat.py:_gpu_preprocess (ScaleIntensityRange, Spacing, CenterSpatialCrop, SpatialPad), i.e. what
              produced runs/external_baselines/ctrate/ct_chat_fix/embeddings
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CTCLIP_DIR = Path(os.environ.get("ADARAG_CTCLIP_DIR", "/workspace/code/CT-CLIP"))
CKPT = Path(os.environ.get("ADARAG_CTVIT_CKPT", "/workspace/data"))
TARGET = (480, 480, 240)


def load_model(device):
    pkg_dir = CTCLIP_DIR / "transformer_maskgit" / "transformer_maskgit"
    if "transformer_maskgit" not in sys.modules:
        pkg = types.ModuleType("transformer_maskgit")
        pkg.__path__ = [str(pkg_dir)]
        sys.modules["transformer_maskgit"] = pkg
    from transformer_maskgit.ctvit import CTViT
    if str(device) == "cpu":
        _cpu_shim()
    m = CTViT(dim=512, codebook_size=8192, image_size=480, patch_size=20, temporal_patch_size=10, spatial_depth=4,
              temporal_depth=4, dim_head=32, heads=8)
    m.load_state_dict(torch.load(str(CKPT), map_location="cpu", weights_only=False))
    return m.eval().to(device)


def _cpu_shim():
    """CT-CLIP's attention.py / ctvit.py hard-code torch.device('cuda'); for CPU-only tests their module-level `torch`
    is swapped for a proxy whose device('cuda') is the CPU. Never used on GPU runs."""
    class _T:
        def __getattr__(self, k):
            return getattr(torch, k)

        @staticmethod
        def device(*a, **k):
            return torch.device("cpu")
    for name in ("transformer_maskgit.attention", "transformer_maskgit.ctvit"):
        sys.modules[name].torch = _T()


def _crop_pad(t):
    h, w, d = t.shape
    dh, dw, dd = TARGET
    hs, ws, ds = max((h - dh) // 2, 0), max((w - dw) // 2, 0), max((d - dd) // 2, 0)
    t = t[hs:min(hs + dh, h), ws:min(ws + dw, w), ds:min(ds + dd, d)]
    ph, pw, pd = dh - t.size(0), dw - t.size(1), dd - t.size(2)
    t = F.pad(t, (pd // 2, pd - pd // 2, pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), value=-1)
    return t.permute(2, 0, 1).unsqueeze(0)


def preprocess(hu, spacing, path, device):
    """hu: (X,Y,Z) float64 HU (variant already applied), spacing per array axis -> (1,240,480,480) float32 on device."""
    xy, z = float(spacing[0]), float(spacing[2])
    if path in ("ctclip", "clipafter"):
        a = torch.as_tensor(np.ascontiguousarray(hu), dtype=torch.float64, device=device)
        if path == "ctclip":
            a = a.clamp(-1000, 1000)
        a = a.permute(2, 0, 1)[None, None]                       # (1,1,Z,X,Y)
        cur, tgt = (z, xy, xy), (1.5, 0.75, 0.75)
        size = [int(a.shape[2 + i] * cur[i] / tgt[i]) for i in range(3)]
        a = F.interpolate(a, size=size, mode="trilinear", align_corners=False)[0, 0]
        a = a.permute(1, 2, 0)                                   # (X,Y,Z)
        if path == "clipafter":
            a = a.clamp(-1000, 1000)
        a = (a / 1000.0).float()
        return _crop_pad(a)
    if path == "monai":
        from monai.data import MetaTensor
        from monai.transforms import CenterSpatialCrop, Compose, ScaleIntensityRange, SpatialPad, Spacing
        t = torch.as_tensor(np.ascontiguousarray(hu), dtype=torch.float32, device=device)[None]
        mt = MetaTensor(t, affine=torch.diag(torch.tensor([xy, xy, z, 1.0], dtype=torch.float64)))
        out = Compose([ScaleIntensityRange(a_min=-1000.0, a_max=1000.0, b_min=-1.0, b_max=1.0, clip=True),
                       Spacing(pixdim=(0.75, 0.75, 1.5), mode="trilinear", align_corners=False),
                       CenterSpatialCrop(roi_size=TARGET),
                       SpatialPad(spatial_size=TARGET, value=-1.0, method="symmetric")])(mt)
        return out.as_tensor().permute(0, 3, 1, 2).contiguous().float()
    raise ValueError(path)


@torch.inference_mode()
def features(model, x):
    tok = model(x.unsqueeze(0), return_encoded_tokens=True)      # (1,24,24,24,512)
    tok = tok.reshape(-1, tok.shape[-1]).float()
    return tok.max(0).values.cpu().numpy(), tok.mean(0).cpu().numpy()
