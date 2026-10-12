#!/usr/bin/env python3
"""Linear-probe F1 CEILING per encoder on the in-house cohort (87 labels).

probe_bench cached per-encoder embeddings for the in-house cohort with the 87-label GT + patient
groups (results/embeddings/<enc>_inhouse.pt: embeddings[N,D], labels[N,87], groups[N]). This
runs the standard frozen-encoder linear probe — per-label LogReg(C=1, balanced) + StandardScaler,
5-fold patient-disjoint GroupKFold, out-of-fold preds @0.5 — and reports macro/micro-F1.

This is the ENCODER CEILING on the SAME 87 labels + SAME cohort as our RATE report-gen F1
(evaluation/inhouse_rate) → a direct reference: how much abnormality info the frozen features carry,
vs what the report-gen decoder actually recovers.

  python scripts/arm3/linear_probe_inhouse.py
"""
import os, torch, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

EMB = "/workspace/data/inhouse_probe/embeddings"
ENCS = ["colipri-crm", "curia2", "flexict", "flexict3d", "merlin", "pillar0",
        "spectre-large", "ctssg", "voxelfm", "ctfm", "ctclip"]


def probe(X, Y, groups, folds=5):
    oof = np.zeros_like(Y)
    for tr, te in GroupKFold(n_splits=folds).split(X, Y[:, 0], groups):
        sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
        for j in range(Y.shape[1]):
            if Y[tr, j].sum() == 0:      # label absent in this train fold → predict 0
                continue
            clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
            clf.fit(Xtr, Y[tr, j]); oof[te, j] = clf.predict(Xte)
    return (100 * f1_score(Y, oof, average="macro", zero_division=0),
            100 * f1_score(Y, oof, average="micro", zero_division=0))


def main():
    print(f"{'encoder':16} {'dim':>5} {'macroF1':>8} {'microF1':>8}   (linear probe, 87 in-house labels, 5-fold GroupKFold)")
    print("-" * 70)
    for enc in ENCS:
        p = f"{EMB}/{enc}_inhouse.pt"
        if not os.path.exists(p):
            print(f"{enc:16}  (no cache)"); continue
        d = torch.load(p, weights_only=False, map_location="cpu")
        X = d["embeddings"].float().numpy(); Y = d["labels"].numpy().astype(int); g = d["groups"]
        ma, mi = probe(X, Y, g)
        print(f"{enc:16} {X.shape[1]:>5} {ma:>8.1f} {mi:>8.1f}", flush=True)


if __name__ == "__main__":
    main()
