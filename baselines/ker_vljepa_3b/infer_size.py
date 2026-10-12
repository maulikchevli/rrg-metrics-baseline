"""Ker-VLJEPA-3B with every slice resized to KER_SIZE x KER_SIZE (nearest, as in the LeJEPA encoder's crop pipeline:
whole-slice global crops were resized to 224 px) instead of the README snippet's native resolution (504 / 1022 px).
Size test on 128 CT-RATE volumes (2026-10-12): macro-F1 native .350 / 224 px .428 (paper .429) / 518 px .399; device
mentions 78% / 25% / 59% (reference 8%). So 224 px is the input the report model was trained on.
    KER_SIZE=224 KER_VOLS=<list> python infer_size.py --shard i/n --out-dir DIR      (CT-RATE; list = VolumeNames)
    infer_inhouse.py applies the same resize when KER_SIZE is set (in-house cohort).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import infer as I  # noqa: E402
from common import ctrate  # noqa: E402

SIZE = int(os.environ.get("KER_SIZE", "224"))


def preprocess(vol):
    """infer.preprocess with a fixed SIZE x SIZE output: (H, W, D) HU -> (D, 1, SIZE, SIZE)."""
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(vol).float().permute(2, 0, 1).unsqueeze(1)
    x = torch.clamp(x, I.CLIP_MIN, I.CLIP_MAX)
    x = (x - I.CLIP_MIN) / I.RANGE
    x = (x - I.NORM_MEAN) / I.NORM_STD
    return F.interpolate(x, size=(SIZE, SIZE), mode="nearest")


def apply():
    I.preprocess = preprocess
    I.ARM = f"ker_vljepa_3b_size{SIZE}"


if __name__ == "__main__":
    apply()
    vols = [v.strip() for v in open(os.environ["KER_VOLS"]) if v.strip()]
    ctrate.eval_volumes = lambda: list(vols)
    sys.exit(I.main())
