"""ViSD-Boost organ embeddings (4 x 256, L2-normalised), re-implemented from the official pieces because the AdaRAG
authors did not release their extraction (GitHub README:66-69).

Input chain (fVLM data scripts @ 723a1f9, which ViSD-Boost follows; replicated in memory with the same MONAI 1.3.2
transforms instead of writing intermediate NIfTIs):
  fix_data.py:41-47     HU variant (volumes.Volume.hu_variant), cast to int16
  resize.py:183-196     LoadImaged -> float32 (1,X,Y,Z); spacing |affine diag|; target [int(h*sy), int(w*sx), int(d*sz/3)];
                        Resized trilinear (image) / nearest (label)       [SaveImaged + LoadImaged round trip = identity]
  preprocess.py:127-134 Transposed (0,3,2,1) -> (1,Z,Y,X); ScaleIntensityRanged HU [-1150,350] -> [0,1], clip
  preprocess.py:34-75   crop to the union bbox of the 4 organs + 5 slices (z) / 20 px (y,x); SpatialPadd (112,256,352)
ViSD-Boost eval.py @ 42d18a9 (functions imported from the pinned clone): per organ in test-item order (lung, heart,
esophagus, aorta) whose features are still missing, center_crop to max((112,256,352), organ extent) around that organ,
DivisiblePadd k=(16,32,32), VISDBOOST.forward_test_win (vendored model.py, called unchanged) -> organ_feat_dict.
Window axis (calibration): 'own' = eval.py as written (window mask = the centred organ only, so each organ is encoded
from its own window); 'multi' = the window mask keeps all four organs, so forward_test_win also encodes (and later
windows overwrite) every other intact organ in the window, the semantics the authors' custom extractor may have had.
Weights axis: 'best_e2e' = data/retrieval/best_e2e.pth of the AdaRAG bundle (strict, as inference_rag.py:163) or
'official' = ViSD-Boost checkpoint_vqvae.pth then checkpoint.pth (strict=False, as eval.py:254-264).
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import sys
from pathlib import Path

import numpy as np
import torch

ORGANS = ("lung", "heart", "esophagus", "aorta")
ROI = (112, 256, 352)
IMAGE_PREFIXES = ("visual_encoder.", "encoder.", "decoder.", "vq_layer.", "id_projs.", "res_projs1.", "res_projs2.",
                  "vision_projs.", "query_tokens", "attention.")
EB = Path(__file__).resolve().parent.parent
BUNDLE = Path(os.environ.get("ADARAG_BUNDLE", EB / "_work/hf_adaragct"))
VISD_CODE = BUNDLE / "data/retrieval/visd_boost"          # vendored lavis (transformers >= 4.40 patch, NOTICE.md)
VISD_EVAL = EB / "_work/third_party/adaragct_visdboost/eval.py"
OFFICIAL = Path(os.environ.get("ADARAG_VISD_OFFICIAL", BUNDLE / "visdboost_official"))


def _eval_module():
    spec = importlib.util.spec_from_file_location("visd_eval_official", VISD_EVAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_E = None


def E():
    global _E
    if _E is None:
        _E = _eval_module()
    return _E


def build_model():
    if str(VISD_CODE) not in sys.path:
        sys.path.insert(0, str(VISD_CODE))
    from lavis.utils.vit import ViT
    from lavis.utils.model import VISDBOOST
    from lavis.utils.med import XBertEncoder
    image_encoder = ViT(in_channels=1, img_size=ROI, patch_size=(16, 16, 32), num_classes=0, dropout_rate=0.1,
                        qkv_bias=True)
    text_encoder = XBertEncoder.from_config(None, from_pretrained=True)    # as eval.py / inference_rag.py; unused here
    return VISDBOOST(image_encoder=image_encoder, text_encoder=text_encoder)


def load_model(weights, device):
    model = build_model()
    want = {k for k in model.state_dict() if k.startswith(IMAGE_PREFIXES)}
    if weights == "best_e2e":
        ck = torch.load(BUNDLE / "data/retrieval/best_e2e.pth", map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        got = set(ck["model"])
    elif weights == "official":
        got = set()
        for f in ("checkpoint_vqvae.pth", "checkpoint.pth"):
            ck = torch.load(OFFICIAL / f, map_location="cpu", weights_only=False)
            sd = ck["model"] if "model" in ck else ck
            sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}   # DDP prefix, if any
            model.load_state_dict(sd, strict=False)
            got |= set(sd)
    else:
        raise ValueError(weights)
    miss = sorted(want - got)
    if miss:
        raise RuntimeError(f"{weights}: image-path weights missing from checkpoint: {miss[:5]} (+{len(miss) - 5})")
    model.text_encoder = None                         # forward_test_win never touches text
    return model.eval().to(device)


def preprocess(hu, mask, spacing, device):
    """(X,Y,Z) HU array + 4-label mask in L,P,S order -> (image (1,Z,Y,X) in [0,1], label (1,Z,Y,X)) as fVLM writes
    processed_*_images / masks, or (None, None) when the mask is empty."""
    from monai import transforms as T
    img = np.asarray(hu)
    img = np.clip(img, -32768, 32767).astype(np.int16)                 # fix_data.py: sitk.Cast(..., sitkInt16)
    d = {"image": torch.from_numpy(img.astype(np.float32))[None].to(device),
         "label": torch.from_numpy(np.asarray(mask).astype(np.float32))[None].to(device)}
    sp = [abs(float(s)) for s in spacing]
    _, h, w, dd = d["image"].shape
    scale = [sp[i] / r for i, r in enumerate((1.0, 1.0, 3.0))]
    target = [int(h * scale[1]), int(w * scale[0]), int(dd * scale[2])]  # resize.py:186 (sic: h uses scale[1])
    d = T.Resized(spatial_size=target, keys=["image"], mode="trilinear")(d)
    d = T.Resized(spatial_size=target, keys=["label"], mode="nearest")(d)
    d = T.Transposed(keys=["image", "label"], indices=(0, 3, 2, 1))(d)
    d = T.ScaleIntensityRanged(keys=["image"], a_min=-1150, a_max=350, b_min=0.0, b_max=1.0, clip=True)(d)
    image, label = d["image"], d["label"]
    old = torch.unique(torch.as_tensor(label))
    if (torch.as_tensor(label) > 0).sum() == 0:
        return None, None
    coords = torch.nonzero(torch.as_tensor(label)[0] > 0)                 # == np.nonzero(label[0]) (labels >= 0)
    mn = coords.min(0).values.cpu()
    mx = coords.max(0).values.cpu()
    ext = torch.tensor([5, 20, 20])
    mn = torch.maximum(mn - ext, torch.tensor([0, 0, 0]))
    mx = torch.minimum(mx + ext, torch.tensor(list(image.shape[1:])))
    sl = (slice(None), slice(int(mn[0]), int(mx[0])), slice(int(mn[1]), int(mx[1])), slice(int(mn[2]), int(mx[2])))
    d = {"image": image[sl], "label": label[sl]}
    assert torch.equal(torch.unique(torch.as_tensor(d["label"])), old)    # preprocess.py:66
    d = T.SpatialPadd(keys=["image"], spatial_size=ROI, mode="constant", constant_values=0)(d)
    d = T.SpatialPadd(keys=["label"], spatial_size=ROI, mode="constant", constant_values=0)(d)
    return torch.as_tensor(d["image"]).float(), torch.as_tensor(d["label"]).float()


def windows(image, label, window):
    """eval.py:296-328 window loop without the model: yields (organ_id, window image (1,1,d,h,w), window mask) in the
    order eval.py would crop them; the caller tells the generator which organs already have features."""
    from monai import transforms as T
    pad = T.DivisiblePadd(keys=["image", "label"], k=(16, 32, 32), mode="constant", constant_values=0, method="end")
    image5, mask5 = image[None], label[None]
    for oid, organ in enumerate(ORGANS):
        binm = torch.eq(mask5, oid + 1)
        if not bool(binm.any()):
            continue
        wimg, wbin = E().center_crop(image5, binm, crop_size=ROI)
        if window == "own":
            wmask = wbin.float()
            wmask[wmask == 1] = oid + 1
        elif window == "multi":
            wmask, _ = E().center_crop(mask5, binm, crop_size=ROI)
            wmask = wmask.float()
        else:
            raise ValueError(window)
        p = pad({"image": wimg[0], "label": wmask[0]})
        yield oid, organ, torch.as_tensor(p["image"])[None], torch.as_tensor(p["label"])[None]


@torch.inference_mode()
def features(model, image, label, window):
    """-> ({organ: (256,) float32}, n_windows, n_incomplete_msgs). Organs with no feature are absent."""
    sizes = {o: int(torch.eq(label, i + 1).sum().item()) for i, o in enumerate(ORGANS)}
    present = [o for o in ORGANS if sizes[o] > 0]
    feats, nwin, buf = {}, 0, io.StringIO()
    gen = windows(image, label, window)
    for oid, organ, wimg, wmask in gen:
        if organ in feats:                     # eval.py: `if not len(v)` -- already has logits/features
            continue
        nwin += 1
        with contextlib.redirect_stdout(buf):
            model.forward_test_win(wimg, wmask, {}, present, {}, feats, sizes, skip_organ=oid)
    out = {o: np.asarray(v, dtype=np.float32).reshape(-1) for o, v in feats.items()}
    return out, nwin, buf.getvalue().count("Incomplete")
