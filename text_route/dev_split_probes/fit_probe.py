#!/usr/bin/env python3
"""Fit the 18-label CT-RATE finding probes on the DEV split only, choose their thresholds on dev only, and apply them
to target cohorts. Nothing is fitted or tuned on a test cohort.

Recipe = the stored probe (report_generation/evaluation/findings/linear_probe_ctrate.py -> probe_eval.ProbeConfig
defaults: per-class L2 logistic regression, C=1, class_weight=balanced, lbfgs, max_iter 2000, no standardization,
5-fold patient-grouped OOF, seed 42), imported unchanged:
  1. OOF probabilities on dev (5-fold, grouped by patient)  ->  per-class F1-optimal threshold on dev OOF
     (grid 0.02..0.98, step 0.01; the stored THR were tuned the same way, but on the test set)
  2. one probe per class fitted on ALL dev  ->  probabilities for each target
Outputs (--out): thresholds.json, dev_oof.npz, probe_<target>.npz (record.load_colipri format: ids, probs, labels),
fit_record.json (dev n, patients, per-class prevalence, dev OOF F1 at the chosen thresholds, and for a target that
carries labels, its F1 at the dev thresholds: diagnostic only, never used for any choice).

    <py> fit_probe.py --dev-emb dev_stored.pt --dev-ids dev_ids.csv --out probes/stored \
         --target ctrate_val=/workspace/data/ct_rate_embeddings/colipri-crm_ctrate.pt[:dedup] ...
A target suffixed ':dedup' is reduced to one reconstruction per study (ctrate_recon_dedup.lowest_recon_indices),
as the stored probe was (1,564 studies).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

FIND = Path("/workspace/code/text_route/probes")
sys.path.insert(0, str(FIND))
sys.path.insert(0, str(FIND.parent / "inference"))
import probe_eval as PE  # noqa: E402

GRID = np.round(np.arange(0.02, 0.985, 0.01), 2)


def load(path):
    import torch
    o = torch.load(path, map_location="cpu", weights_only=False)
    X = o["embeddings"].numpy().astype(np.float64)
    Y = o["labels"].numpy().astype(np.float64) if o.get("labels") is not None else None
    return X, Y, [str(i) for i in o["ids"]], [str(c) for c in (o.get("label_columns") or [])]


def f1(y, p):
    tp = float(((p == 1) & (y == 1)).sum()); fp = float(((p == 1) & (y == 0)).sum()); fn = float(((p == 0) & (y == 1)).sum())
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-emb", required=True)
    ap.add_argument("--dev-ids", required=True, help="csv: VolumeName, patient (the dev split)")
    ap.add_argument("--target", action="append", default=[], help="name=path[:dedup]")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pandas as pd
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = PE.ProbeConfig()

    X, Y, ids, labels = load(a.dev_emb)
    split = pd.read_csv(a.dev_ids)
    pat = dict(zip(split["VolumeName"].astype(str), split["patient"].astype(str)))
    miss = [i for i in ids if i not in pat]
    if miss:
        raise SystemExit(f"{len(miss)} embedding ids not in the dev split, e.g. {miss[:3]}")
    if set(pat) - set(ids):
        raise SystemExit(f"{len(set(pat) - set(ids))} dev volumes have no embedding")
    groups = [pat[i] for i in ids]

    oof = PE.pool_predictions(X, Y, cfg, groups=groups).numpy()
    thr, dev_f1, prev = {}, {}, {}
    for c, lab in enumerate(labels):
        y = Y[:, c]; prev[lab] = float(y.mean())
        if y.sum() == 0:
            thr[lab] = 0.5; dev_f1[lab] = float("nan"); continue
        scores = [f1(y, (oof[:, c] >= t).astype(int)) for t in GRID]
        k = int(np.nanargmax(scores)); thr[lab] = float(GRID[k]); dev_f1[lab] = float(scores[k])
    np.savez(out / "dev_oof.npz", ids=np.array(ids), probs=oof, targets=Y, labels=np.array(labels))
    json.dump(thr, open(out / "thresholds.json", "w"), indent=1)

    rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "dev_emb": a.dev_emb, "dev_emb_sha256": sha(a.dev_emb),
           "dev_ids": a.dev_ids, "n_dev": len(ids), "n_dev_patients": len(set(groups)),
           "config": {k: repr(getattr(cfg, k)) for k in dir(cfg) if not k.startswith("_") and not callable(getattr(cfg, k))},
           "grid": [float(GRID[0]), float(GRID[-1]), 0.01], "prevalence_dev": prev, "thresholds": thr,
           "dev_oof_f1_at_thr": dev_f1, "dev_oof_macro_f1_at_thr": float(np.nanmean(list(dev_f1.values()))),
           "targets": {}}
    from ctrate_recon_dedup import lowest_recon_indices
    for t in a.target:
        name, spec = t.split("=", 1)
        dedup = spec.endswith(":dedup"); path = spec[:-6] if dedup else spec
        Xt, Yt, idt, labt = load(path)
        if dedup:
            keep = np.array(lowest_recon_indices(idt), dtype=int)
            Xt = Xt[keep]; idt = [idt[j] for j in keep]; Yt = Yt[keep] if Yt is not None else None
        pt = PE._fit_predict_fold(X, Y, Xt, cfg)
        np.savez(out / f"probe_{name}.npz", ids=np.array(idt), probs=pt, labels=np.array(labels))
        info = {"path": path, "sha256": sha(path), "dedup": dedup, "n": len(idt)}
        if Yt is not None and labt == labels:     # diagnostic only: the target's own labels are never used to choose
            per = {lab: f1(Yt[:, c], (pt[:, c] >= thr[lab]).astype(int)) for c, lab in enumerate(labels)}
            info["diagnostic_f1_at_dev_thr"] = per
            info["diagnostic_macro_f1_at_dev_thr"] = float(np.nanmean(list(per.values())))
        rec["targets"][name] = info
        print(f"[{name}] n={len(idt)} -> {out / f'probe_{name}.npz'}", flush=True)
    json.dump(rec, open(out / "fit_record.json", "w"), indent=1)
    print(json.dumps({k: rec[k] for k in ("n_dev", "n_dev_patients", "dev_oof_macro_f1_at_thr")}), flush=True)


if __name__ == "__main__":
    main()
