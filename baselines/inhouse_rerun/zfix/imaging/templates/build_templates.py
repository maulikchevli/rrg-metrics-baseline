"""CT-RATE orientation templates for the zfix imaging gates (public CT-RATE data only; run once, outputs are committed here).

  ctrate_input_bone_zprofile.npy  (192,)     mean over CT-RATE validation ENCODER INPUTS (/workspace/data/ct_rate/
                                             _colipri_cache/validation/<v>.pt = preprocess_ct output, the CT-RATE training
                                             tensor layout) of the per-slice fraction of bone voxels (>= 400 HU, i.e.
                                             >= 0.4 after the [-1000, 1000] -> [-1, 1] map) along axis 2 (z, S up)
  ctrate_token_zprofile.npy       (24, 768)  mean over CT-RATE validation COLIPRI tokens (/workspace/data/ct_rate_embeddings/
                                             validation/<v>.pt, 13824 x 768, 'b c x y z -> b (x y z) c') of the token mean
                                             over x and y, per z row
  meta.json                                  sources, counts, and the held-out check (share of held-out CT-RATE volumes
                                             whose profile matches the template better unflipped than z-flipped)

The synthetic-test volumes (tests/: valid_1000_a_1, valid_1003_a_1) are excluded from the templates.

    <.venv python> build_templates.py [--n-input 100] [--n-token 80] [--n-heldout 300]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CACHE = Path("/workspace/data/ct_rate/_colipri_cache/validation")
TOK = Path("/workspace/data/ct_rate_embeddings/validation")
EXCLUDE = {"valid_1000_a_1", "valid_1003_a_1"}
BONE_MIN = 0.4


def input_profile(p):
    torch.set_num_threads(1)
    x = torch.load(p, map_location="cpu", weights_only=True).float()
    return (x[0] >= BONE_MIN).float().mean(dim=(0, 1)).numpy()


def token_profile(p):
    torch.set_num_threads(1)
    d = torch.load(p, map_location="cpu", weights_only=False)
    t = (d["tokens"] if isinstance(d, dict) else d).float().numpy().reshape(24, 24, 24, -1)
    return t.mean(axis=(0, 1))


def zc(p, t):
    p = p - p.mean(0)
    t = t - t.mean(0)
    return float((p * t).sum() / (np.linalg.norm(p) * np.linalg.norm(t)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-input", type=int, default=100)
    ap.add_argument("--n-token", type=int, default=80)
    ap.add_argument("--n-heldout", type=int, default=300)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    meta = {"built": time.strftime("%F %T"), "bone_min": BONE_MIN}
    with Pool(a.workers) as pool:
        for name, src, fn, n, shape in (("input_bone", CACHE, input_profile, a.n_input, (192,)),
                                        ("token", TOK, token_profile, a.n_token, (24, 768))):
            fs = sorted(f for f in os.listdir(src) if f.endswith(".pt") and f[:-3] not in EXCLUDE)
            random.Random(0).shuffle(fs)
            tr, ho = fs[:n], fs[n:n + a.n_heldout]
            P = pool.map(fn, [str(src / f) for f in tr])
            tm = np.mean(P, 0)
            assert tm.shape == shape, (name, tm.shape)
            H = pool.map(fn, [str(src / f) for f in ho])
            up = [zc(h, tm) > zc(h[::-1], tm) for h in H]
            out = HERE / f"ctrate_{name}_zprofile.npy"
            np.save(out, tm.astype(np.float32))
            meta[name] = {"file": out.name, "source": str(src), "n_template": len(tr), "template_volumes": [f[:-3] for f in tr],
                          "n_heldout": len(H), "heldout_upright": int(sum(up)),
                          "heldout_upright_share": round(float(np.mean(up)), 4)}
            print(f"{name}: template from {len(tr)} volumes; held-out CT-RATE upright {sum(up)}/{len(H)} -> {out}")
    (HERE / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
