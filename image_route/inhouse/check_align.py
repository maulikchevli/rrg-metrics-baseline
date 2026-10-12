"""Gate: are COLIPRI patch tokens aligned with the mask weights they will be pooled with?

Scores every scan's tokens with the CT-RATE organ probes (align_probe.npz) against its cached mask weights under all 8
axis flips. Aligned caches peak at '---' (no flip); the in-house NPZ-affine bug peaks at 'xy-'.
Exit 0 iff >= --min-frac of scans peak unflipped AND mean unflipped AUC >= --min-auc.

    <vlm_rrg venv python> check_align.py --tok-dir D --weights-dir W [--n 40] [--skip-stems FILE]
"""
import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
FLIPS = list(itertools.product([0, 1], repeat=3))
NAME = ["".join("xyz"[a] if f[a] else "-" for a in range(3)) for f in FLIPS]


def auc(y, s):
    """rank AUC (ties averaged)"""
    order = np.argsort(s, kind="mergesort"); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    r = (np.bincount(inv, r) / cnt)[inv]
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok-dir", required=True); ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--n", type=int, default=40); ap.add_argument("--skip-stems", default=None)
    ap.add_argument("--min-frac", type=float, default=0.9); ap.add_argument("--min-auc", type=float, default=0.93)
    ap.add_argument("--require-like", default=None, help="old token dir: fail if >0.5%% of its scans are missing here")
    a = ap.parse_args()
    if a.require_like:
        old = {p.name for p in Path(a.require_like).glob("*.pt")}; new = {p.name for p in Path(a.tok_dir).glob("*.pt")}
        miss = len(old - new)
        print(f"[check_align] {a.tok_dir}: {len(new)} scans, {len(old)} in the old cache, {miss} of those missing")
        if miss > 0.005 * len(old):
            print("[check_align] FAIL (incomplete)"); return 1
    P = np.load(HERE / "align_probe.npz")
    skip = set(open(a.skip_stems).read().split()) if a.skip_stems else set()
    stems = [p.stem for p in sorted(Path(a.tok_dir).glob("*.pt"))
             if p.stem not in skip and (Path(a.weights_dir) / p.name).exists()][: a.n]
    if not stems:
        print("[check_align] no scans with both tokens and weights"); return 2
    A = np.full((len(stems), len(P["slots"]), 8), np.nan)
    for i, s in enumerate(stems):
        t = torch.load(Path(a.tok_dir) / f"{s}.pt", weights_only=False, map_location="cpu")["tokens"].float().numpy()
        w = torch.load(Path(a.weights_dir) / f"{s}.pt", weights_only=False, map_location="cpu")["weights"].float().numpy()
        z = (((t - P["pca_mean"]) @ P["pca_comp"].T) - P["mu"]) / P["sd"]
        sc = z @ P["coef"].T + P["intercept"]
        for j, slot in enumerate(P["slots"]):
            for k, f in enumerate(FLIPS):
                g = w[slot].reshape(24, 24, 24)
                for ax in range(3):
                    if f[ax]: g = np.flip(g, ax)
                y = g.reshape(-1) > 0.5
                if 0 < y.sum() < len(y): A[i, j, k] = auc(y, sc[:, j])
    best = np.nanargmax(np.nanmean(A, 1), 1); cnt = np.bincount(best, minlength=8)
    frac = cnt[0] / len(stems); mauc = float(np.nanmean(A[:, :, 0]))
    print(f"[check_align] {a.tok_dir}: n={len(stems)}  mean AUC per flip: "
          + " ".join(f"{NAME[k]}={np.nanmean(A[:, :, k]):.3f}" for k in range(8)))
    print(f"[check_align] best flip per scan: " + ", ".join(f"{NAME[k]}={cnt[k]}" for k in range(8) if cnt[k])
          + f"  -> unflipped {frac:.0%}, AUC {mauc:.3f}")
    ok = frac >= a.min_frac and mauc >= a.min_auc
    print(f"[check_align] {'PASS' if ok else 'FAIL'}"); return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
