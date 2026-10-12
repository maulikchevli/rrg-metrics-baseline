#!/usr/bin/env python3
"""Leakage-free frozen-encoder linear-probe baseline on CT-RATE 18-label RATE.

This is the fast, real-n, GPU-free findings-classification baseline for the
ORACLE-CT work stream (handoff steps 2 & 5).  It reuses the **already-cached**
pooled CT-RATE validation embeddings from the sibling ``probe_bench`` project
(``probe_bench/results/embeddings/<model>_ctrate.pt``) — no new GPU extraction
needed — and trains a per-class L2-logistic-regression probe under
patient-grouped k-fold CV, pooling out-of-fold predictions.

Eval unit follows project policy: **one reconstruction per (patient, study)**
(``ctrate_recon_dedup.lowest_recon_indices``) -> 1,564 studies, not 3,039
volumes.  CV folds are grouped by **patient** so no patient straddles
train/test.

Encoders (both leakage-free per the probe_bench benchmark):
  * ``colipri-crm``  768-d  (fast first number)
  * ``pillar0``      1152-d (headline)

Metrics (probe_eval, mirroring probe_bench): per-class PR-AUC (primary) + F1@0.5
with prevalence, macro summaries, 95% bootstrap CIs.  ``compare`` mode runs a
paired bootstrap between two encoders on the identical deduped sample set.

Usage:
  python linear_probe_ctrate.py run  --model pillar0
  python linear_probe_ctrate.py run  --model colipri-crm
  python linear_probe_ctrate.py compare --a pillar0 --b colipri-crm
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent                       # report_generation/
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "evaluation" / "scoring" / "ctfb"))

import probe_eval as PE                          # noqa: E402
from ctrate_recon_dedup import lowest_recon_indices, parse_key_recon  # noqa: E402

EMB_DIR = Path("/workspace/data/inhouse_probe/embeddings")
GT_CSV = Path("/workspace/data/ct_rate/reports/valid_predicted_labels.csv")
OUT_DIR = HERE / "results"

# probe_bench cache filename stems for the leakage-free encoders we headline.
MODEL_FILES = {
    "pillar0": "pillar0_ctrate.pt",
    "colipri-crm": "colipri-crm_ctrate.pt",
}


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_embedding(model: str):
    """Return (X[N,D] np, Y[N,C] np, ids[list], label_columns[list])."""
    fn = MODEL_FILES.get(model, f"{model}_ctrate.pt")
    path = EMB_DIR / fn
    obj = torch.load(path, map_location="cpu", weights_only=False)
    X = obj["embeddings"].numpy().astype(np.float64)
    Y = obj["labels"].numpy().astype(np.float64)
    ids = [str(i) for i in obj["ids"]]
    labels = [str(c) for c in obj["label_columns"]]
    return X, Y, ids, labels


def _verify_labels_against_csv(ids, Y, labels):
    """Sanity check: cached labels match the on-disk 18-label RATE GT."""
    import csv
    gt = {}
    with open(GT_CSV) as f:
        r = csv.DictReader(f)
        cols = r.fieldnames[1:]
        for row in r:
            gt[row["VolumeName"]] = np.array([int(row[c]) for c in cols], dtype=np.float64)
    assert cols == labels, f"label column mismatch:\n cache={labels}\n csv={cols}"
    n_check = 0
    for i, vid in enumerate(ids):
        if vid in gt:
            if not np.array_equal(gt[vid], Y[i]):
                raise AssertionError(f"label mismatch for {vid}")
            n_check += 1
    return n_check


def dedup_and_group(ids):
    """One-recon-per-study dedup + patient group array for the kept subset.

    Returns (keep_idx[np], groups[list]) where groups[j] is the patient key of
    the j-th kept sample."""
    keep = np.array(lowest_recon_indices(ids), dtype=int)
    groups = []
    for j in keep:
        (key, _recon) = parse_key_recon(ids[j])   # key=("valid_1","a")
        groups.append(key[0])                       # patient = "valid_1"
    return keep, groups


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run(model: str, cfg: PE.ProbeConfig, save: bool = True) -> dict:
    X, Y, ids, labels = load_embedding(model)
    n_checked = _verify_labels_against_csv(ids, Y, labels)
    keep, groups = dedup_and_group(ids)
    Xd, Yd = X[keep], Y[keep]
    kept_ids = [ids[j] for j in keep]

    probs = PE.pool_predictions(Xd, Yd, cfg, groups=groups)
    targets = torch.from_numpy(Yd).float()
    point = PE.multilabel_metrics(probs, targets, threshold=cfg.threshold)
    scalar_ci, per_class_ci = PE.bootstrap_metrics(
        probs, targets, cfg.threshold, cfg.n_boot, cfg.seed)

    result = {
        "model": model,
        "n_volumes_total": len(ids),
        "n_studies_dedup": int(len(keep)),
        "n_patients": int(len(set(groups))),
        "n_labels_verified_vs_csv": n_checked,
        "config": dataclasses.asdict(cfg),
        "labels": labels,
        "macro": {
            "pr_auc": {"point": point["macro_pr_auc"], "ci95": scalar_ci.get("macro_pr_auc")},
            "f1": {"point": point["macro_f1"], "ci95": scalar_ci.get("macro_f1")},
            "micro_f1": {"point": point["micro_f1"], "ci95": scalar_ci.get("micro_f1")},
        },
        "per_class": [],
    }
    prai_lo, prai_hi = per_class_ci.get("pr_auc_per_class", ([np.nan] * len(labels),) * 2)
    f1_lo, f1_hi = per_class_ci.get("f1_per_class", ([np.nan] * len(labels),) * 2)
    for i, lbl in enumerate(labels):
        result["per_class"].append({
            "label": lbl,
            "prevalence": point["prevalence_per_class"][i],
            "pr_auc": {"point": point["pr_auc_per_class"][i],
                       "ci95": [prai_lo[i], prai_hi[i]]},
            "f1": {"point": point["f1_per_class"][i], "ci95": [f1_lo[i], f1_hi[i]]},
        })

    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        # pooled predictions for later paired comparison (aligned to kept_ids)
        np.savez(OUT_DIR / f"probe_pooled_{model}.npz",
                 ids=np.array(kept_ids), probs=probs.numpy(),
                 targets=Yd, labels=np.array(labels))
        with open(OUT_DIR / f"probe_{model}.json", "w") as f:
            json.dump(result, f, indent=2)
    return result


def print_table(result: dict):
    m = result
    print(f"\n=== Linear probe: {m['model']} on CT-RATE 18-label RATE ===")
    print(f"    {m['n_studies_dedup']} studies (dedup from {m['n_volumes_total']} vols), "
          f"{m['n_patients']} patients | probe: L2-logreg, {m['config']['strategy']} "
          f"{m['config']['folds']}-fold, C={m['config']['C']}, thr={m['config']['threshold']}")
    ma = m["macro"]
    print(f"    MACRO  PR-AUC {ma['pr_auc']['point']:.3f} "
          f"[{ma['pr_auc']['ci95'][0]:.3f},{ma['pr_auc']['ci95'][1]:.3f}]   "
          f"F1 {ma['f1']['point']:.3f} "
          f"[{ma['f1']['ci95'][0]:.3f},{ma['f1']['ci95'][1]:.3f}]   "
          f"micro-F1 {ma['micro_f1']['point']:.3f}")
    print(f"    {'label':<32} {'prev':>6} {'PR-AUC':>7} {'lift':>6} {'F1@.5':>7}")
    for pc in sorted(m["per_class"], key=lambda d: d["prevalence"], reverse=True):
        prev = pc["prevalence"]
        pra = pc["pr_auc"]["point"]
        lift = (pra / prev) if prev > 0 else float("nan")
        print(f"    {pc['label']:<32} {prev:>6.3f} {pra:>7.3f} {lift:>6.2f} "
              f"{pc['f1']['point']:>7.3f}")


def compare(a: str, b: str, n_boot: int = 1000, seed: int = 42):
    fa = np.load(OUT_DIR / f"probe_pooled_{a}.npz", allow_pickle=True)
    fb = np.load(OUT_DIR / f"probe_pooled_{b}.npz", allow_pickle=True)
    ids_a = list(fa["ids"]); ids_b = list(fb["ids"])
    labels = [str(x) for x in fa["labels"]]
    assert labels == [str(x) for x in fb["labels"]], "label mismatch"
    # align b to a's id order
    posb = {vid: i for i, vid in enumerate(ids_b)}
    common = [vid for vid in ids_a if vid in posb]
    ia = [ids_a.index(vid) for vid in common]
    ib = [posb[vid] for vid in common]
    pa = torch.from_numpy(fa["probs"][ia]).float()
    pb = torch.from_numpy(fb["probs"][ib]).float()
    tgt = torch.from_numpy(fa["targets"][ia]).float()
    out = PE.compare_paired(pa, pb, tgt, labels, n_boot=n_boot, seed=seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / f"compare_{a}_vs_{b}.json", "w") as f:
        json.dump({"a": a, "b": b, "n_common": len(common), **out}, f, indent=2)
    print(f"\n=== Paired bootstrap: A={a} vs B={b}  (n={len(common)}) ===")
    sc = out["scalar"]
    for k in ("macro_pr_auc", "macro_f1", "micro_f1"):
        d = sc[k]
        print(f"    {k:<14} diff(A-B) {d['diff']:+.3f} "
              f"[{d['ci95_low']:+.3f},{d['ci95_high']:+.3f}]  winner={d['sig']}")
    print("    per-class PR-AUC diffs (sig only):")
    for lbl, d in out["per_class"]["pr_auc_per_class"].items():
        if d["sig"] != "ns":
            print(f"      {lbl:<32} {d['diff']:+.3f} "
                  f"[{d['ci95_low']:+.3f},{d['ci95_high']:+.3f}]  -> {d['sig']}")
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("run")
    pr.add_argument("--model", default="pillar0")
    pr.add_argument("--folds", type=int, default=5)
    pr.add_argument("--C", type=float, default=1.0)
    pr.add_argument("--class-weight", default="balanced")
    pr.add_argument("--n-boot", type=int, default=1000)
    pc = sub.add_parser("compare")
    pc.add_argument("--a", default="pillar0")
    pc.add_argument("--b", default="colipri-crm")
    pc.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    if args.cmd == "run":
        cfg = PE.ProbeConfig(folds=args.folds, C=args.C,
                             class_weight=args.class_weight, n_boot=args.n_boot)
        print_table(run(args.model, cfg))
    elif args.cmd == "compare":
        compare(args.a, args.b, n_boot=args.n_boot)


if __name__ == "__main__":
    os.environ.setdefault("MPLCONFIGDIR", os.environ.get("TMPDIR", "/tmp") + "/mpl")
    main()
