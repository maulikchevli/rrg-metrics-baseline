"""CT-RATE orientation templates for the zfix3_nv gates (NV-Reason-CT geometry; public CT-RATE data only; run once, the
outputs are committed here). The NV twin of zfix/imaging/templates/build_templates.py.

  nv_ctrate_input_bone_zprofile.npy  (192,)     mean over CT-RATE validation NV ENCODER INPUTS (the authors' ImageLoader3D
                                                output for /workspace/data/ct_rate NIfTIs: (1, 192, 192, 192), axes S, P, L
                                                after its transpose) of the per-slice fraction of bone voxels (>= 0.4, i.e.
                                                >= 400 HU) along the S axis (index 0 = inferior)
  nv_ctrate_token_zprofile.npy       (24, 864)  mean over CT-RATE validation NV tokens (/workspace/data/ct_rate_embeddings/
                                                nvreason_ct/validation/<v>.pt, 13824 x 864, flattened (d h w) = (S, P, L))
                                                of the token mean over P and L, per S row
  meta.json                                     sources, counts, held-out checks: share of held-out CT-RATE volumes whose
                                                profile matches the template better as is than z-flipped, and the organ-probe
                                                signatures (align_probe_nv.npz) on held-out tokens: lungs above liver, liver
                                                right of spleen, as is and z-flipped in memory

The synthetic-test volume (tests/: valid_1000_a_1) and its neighbour valid_1003_a_1 are excluded from the templates.

    HF_HOME=/workspace/data/hf_cache HF_HUB_OFFLINE=1 PYTHONPATH=<repo> <.venv python> build_templates_nv.py
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NV = HERE.parent
REPO = NV.parents[3]
TOK = Path("/workspace/data/ct_rate_embeddings/nvreason_ct/validation")
CT_ROOT = Path("/workspace/data/ct_rate")
PROBE = REPO / "runs/nvreason_ct_inhouse/align_probe_nv.npz"
EXCLUDE = {"valid_1000_a_1", "valid_1003_a_1"}
BONE_MIN = 0.4
_L = {}


def _loader():
    if "l" not in _L:
        torch.set_num_threads(1)
        from vlm_rrg.models.vlm_3d.nvreason_encoder import load_nvreason_ct_loader
        _L["l"] = load_nvreason_ct_loader()
    return _L["l"]


def input_profile(stem):
    from vlm_rrg.data.ct_rate import resolve_volume_path
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = _loader().load_image(str(resolve_volume_path(CT_ROOT, stem + ".nii.gz")), normalize_mode="ct",
                                 anatomy_region="chest")
    return (x[0] >= BONE_MIN).float().mean(dim=(1, 2)).numpy()


def load_tok(stem):
    torch.set_num_threads(1)
    d = torch.load(TOK / f"{stem}.pt", map_location="cpu", weights_only=False)
    return (d["tokens"] if isinstance(d, dict) else d).float().numpy()


def token_profile(stem):
    return load_tok(stem).reshape(24, 24, 24, -1).mean(axis=(1, 2))


def probe_sig(stem):
    """(lung - liver z, spleen - liver x) of the top-200 probe tokens, as is and with the token grid z-flipped"""
    sys.path.insert(0, str(NV))
    import gate_nv
    t = load_tok(stem)
    flipped = t.reshape(24, 24, 24, -1)[::-1].reshape(13824, -1)
    a, b = gate_nv.probe_signature(t), gate_nv.probe_signature(flipped)
    return a + b


def zc(p, t):
    p = p - p.mean(0)
    t = t - t.mean(0)
    return float((p * t).sum() / (np.linalg.norm(p) * np.linalg.norm(t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-input", type=int, default=100)
    ap.add_argument("--n-token", type=int, default=80)
    ap.add_argument("--n-heldout", type=int, default=300)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    meta = {"built": time.strftime("%F %T"), "bone_min": BONE_MIN, "probe": str(PROBE)}
    stems = sorted(f[:-3] for f in os.listdir(TOK) if f.endswith(".pt") and f[:-3] not in EXCLUDE)
    with get_context("spawn").Pool(a.workers) as pool:
        for name, fn, n, shape in (("input_bone", input_profile, a.n_input, (192,)),
                                   ("token", token_profile, a.n_token, (24, 864))):
            fs = list(stems)
            random.Random(0).shuffle(fs)
            tr, ho = fs[:n], fs[n:n + a.n_heldout]
            P = pool.map(fn, tr, chunksize=1)
            tm = np.mean(P, 0)
            assert tm.shape == shape, (name, tm.shape)
            H = pool.map(fn, ho, chunksize=1)
            up = [zc(h, tm) > zc(h[::-1], tm) for h in H]
            upf = [zc(h[::-1], tm) > zc(h, tm) for h in H]
            out = HERE / f"nv_ctrate_{name}_zprofile.npy"
            np.save(out, tm.astype(np.float32))
            meta[name] = {"file": out.name, "n_template": len(tr), "template_volumes": tr, "n_heldout": len(H),
                          "heldout_upright": int(sum(up)), "heldout_upright_share": round(float(np.mean(up)), 4),
                          "heldout_zflipped_upright_share": round(float(np.mean(upf)), 4)}
            print(f"{name}: template from {len(tr)} volumes; held-out CT-RATE upright {sum(up)}/{len(H)}, "
                  f"z-flipped in memory upright {sum(upf)}/{len(H)} -> {out}", flush=True)
        fs = list(stems)
        random.Random(1).shuffle(fs)
        ho = fs[:a.n_heldout]
        S = np.array(pool.map(probe_sig, ho, chunksize=2))
    meta["probe"] = {"n_heldout": len(ho), "lungs_above_liver": round(float(np.mean(S[:, 0] > 0)), 4),
                     "liver_right_of_spleen": round(float(np.mean(S[:, 1] > 0)), 4),
                     "zflipped_lungs_above_liver": round(float(np.mean(S[:, 2] > 0)), 4),
                     "zflipped_liver_right_of_spleen": round(float(np.mean(S[:, 3] > 0)), 4)}
    print(f"probe on {len(ho)} held-out CT-RATE NV tokens: {meta['probe']}", flush=True)
    (HERE / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
