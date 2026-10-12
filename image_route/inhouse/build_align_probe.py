"""Fit the token<->mask alignment probe used as the re-extraction gate (check_align.py).

Per-organ linear probes (liver, spleen, heart, aorta, stomach, right/left lung, oesophagus) on COLIPRI patch tokens,
trained on CT-RATE val scans whose tokens and v3 mask weights share the torchio RAS grid (verified 2026-10-11:
held-out AUC ~0.99 unflipped). Saved as plain numpy (PCA + standardise + logistic) so the gate needs no sklearn.

    <eval venv python> build_align_probe.py        -> align_probe.npz
"""
import glob
import random
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOK = "/workspace/data/ct_rate_embeddings/validation"
WTS = "/workspace/data/ct_rate_embeddings/anatomical_weights_v3/validation"
ORGANS = ["liver", "spleen", "heart", "aorta", "stomach", "right_lung", "left_lung", "esophagus"]
slots = sorted(yaml.safe_load(open(REPO / "image_route/configs/anatomical_labels_v3.yaml"))["slots"], key=lambda s: int(s["slot"]))
SLOT = [[s["name"] for s in slots].index(o) for o in ORGANS]


def load(stem):
    t = torch.load(f"{TOK}/{stem}.pt", weights_only=False, map_location="cpu")["tokens"].float().numpy()
    w = torch.load(f"{WTS}/{stem}.pt", weights_only=False, map_location="cpu")["weights"].float().numpy()[SLOT]
    idx = np.random.default_rng(abs(hash(stem)) % 2**32).choice(len(t), 2000, replace=False)
    return t[idx], w[:, idx].T > 0.5


if __name__ == "__main__":
    stems = sorted(Path(p).stem for p in glob.glob(f"{WTS}/*.pt"))
    random.seed(0); random.shuffle(stems)
    with Pool(16) as pool:
        got = pool.map(load, stems[:120])
    X = np.concatenate([g[0] for g in got]); Y = np.concatenate([g[1] for g in got])
    pca = PCA(96, random_state=0).fit(X)
    Z = pca.transform(X); mu, sd = Z.mean(0), Z.std(0) + 1e-6
    lrs = [LogisticRegression(C=0.1, max_iter=300).fit((Z - mu) / sd, Y[:, j]) for j in range(len(ORGANS))]
    np.savez(HERE / "align_probe.npz", organs=np.array(ORGANS), slots=np.array(SLOT), pca_mean=pca.mean_,
             pca_comp=pca.components_, mu=mu, sd=sd, coef=np.stack([l.coef_[0] for l in lrs]),
             intercept=np.array([l.intercept_[0] for l in lrs]), train_stems=np.array(stems[:120]))
    print("wrote", HERE / "align_probe.npz")
