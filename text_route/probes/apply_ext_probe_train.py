#!/usr/bin/env python3
"""Apply the HOME-trained expanded-label presence probe to the TRAIN seed volumes.

This is the TRAIN-cohort twin of ``build_ext_probe.py``. It re-fits the exact same
per-label logistic-regression probes on the HOME datasets (RadChestCT 92 labels,
in-house "in-house" 87 labels) and applies them ZERO-SHOT to the CT-RATE *TRAIN* seed
COLIPRI-CRM features, emitting an ext npz with the identical schema that
``record.load_ext`` consumes (same 179 labels, same order, same per-label metadata).

Why this is honest (zero-shot / NO leakage):
  * The probes are fit ONLY on HOME (RadChest/in-house) embeddings + labels via
    ``build_ext_probe.fit_full`` — reused verbatim, not reimplemented.
  * They are then APPLIED to the CT-RATE train features. CT-RATE labels (train OR
    val) are NEVER touched; no train target is ever fit on. The HOME-fit
    ``StandardScaler`` is ``.transform``-applied to the train features, never
    re-fit on them. Cohorts are disjoint (radchest∩ctrate = inhouse∩ctrate = 0), so
    this is a genuine cross-dataset transfer.
  * Re-fitting HOME probes here is deterministic (same seed/config as the VAL
    builder), so the probes — and therefore every HOME-derived metadata column
    (keys/labels/prauc/prevalence/source_dataset/pass_floor/is_dup_of_18/
    reliability_floor) — are identical to the VAL npz. Only ``ids``, ``probs``,
    and ``ct_mention_rate`` differ for the train cohort, exactly as intended.

Output: results/probe_pooled_colipri-crm_ext_train.npz (record.load_ext-compatible).
Runs on CPU, offline. Errors clearly if the train .pt is missing.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/workspace/code/baselines/ct_chat_merlin")

# Reuse the VAL builder's probe-fitting, constants, and dup/display maps verbatim.
import build_ext_probe as BEP  # noqa: E402
import probe_eval as PE  # noqa: E402
from ctrate_recon_dedup import lowest_recon_indices  # noqa: E402

TRAIN_PT = BEP.OUT_DIR / "colipri-crm_ctrate_train_seed.pt"
OUT_NPZ = BEP.OUT_DIR / "probe_pooled_colipri-crm_ext_train.npz"


def load_train_features(train_pt: Path):
    """RAW (un-standardized) train COLIPRI features + one-recon-per-study ids.

    Mirrors build_ext_probe's CT-RATE block (:234-240) but points at the TRAIN
    seed cache and does NOT assert a 1,564-study count. ``lowest_recon_indices``
    is deterministic + id-only; on an already-one-recon seed it is a no-op that
    keeps ids and features perfectly aligned.
    """
    if not train_pt.is_file():
        raise FileNotFoundError(
            f"Train seed embeddings not found: {train_pt}\n"
            "This file is produced by the GPU COLIPRI train encode. Re-run this "
            "applier once that cache exists (it must carry the same torch dict "
            "schema as the VAL cache: embeddings[N,768], ids[N] = train_*.nii.gz)."
        )
    o = torch.load(train_pt, map_location="cpu", weights_only=False)
    if "embeddings" not in o or "ids" not in o:
        raise KeyError(
            f"{train_pt} missing required keys; got {sorted(o.keys())}. "
            "Expected at least 'embeddings' and 'ids'."
        )
    ids_all = [str(i) for i in o["ids"]]
    Xall = o["embeddings"].numpy().astype(np.float64)
    if Xall.shape[0] != len(ids_all):
        raise ValueError(
            f"embeddings rows ({Xall.shape[0]}) != ids ({len(ids_all)}) in {train_pt}"
        )
    keep = lowest_recon_indices(ids_all)  # probe_bench parity; no-op if already deduped
    ct_ids = [ids_all[j] for j in keep]
    Xct = Xall[keep]
    return ct_ids, Xct


def build(train_pt: Path = TRAIN_PT, out_npz: Path = OUT_NPZ, *, dry_run: bool = False):
    os.environ.setdefault("MPLCONFIGDIR",
                          os.environ.get("TMPDIR", "/tmp") + "/mpl")
    BEP.OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Same config the VAL builder uses (explicit standardize + balanced weights).
    cfg = PE.ProbeConfig(strategy="kfold", folds=5, seed=BEP.SEED, C=1.0,
                         standardize=True, class_weight="balanced")

    # --- TRAIN target features (or a dry-run probe-only sanity check) ----------
    if dry_run:
        ct_ids, Xct = None, None
        print("[dry-run] skipping train features; fitting HOME probes only.")
    else:
        ct_ids, Xct = load_train_features(train_pt)
        print(f"[train] {len(ct_ids)} studies x {Xct.shape[1]} dims "
              f"(first id: {ct_ids[0]})")

    rows = []       # per-label metadata (HOME-derived; identical to VAL)
    prob_cols = []  # per-label train probability vector (len == n_train_studies)

    for tag, strategy in (("radchest", "kfold"), ("inhouse", "group_kfold")):
        X, Y, labels, groups = BEP.load_home(tag)
        home_cfg = PE.ProbeConfig(
            strategy=strategy, folds=cfg.folds, seed=cfg.seed, C=cfg.C,
            standardize=cfg.standardize, class_weight=cfg.class_weight)
        print(f"\n=== {tag}: {X.shape[0]} vols, {len(labels)} labels, "
              f"strategy={strategy} ===")
        for i, lab in enumerate(labels):
            key = f"{tag}::{lab}"
            y = Y[:, i]
            npos = int(y.sum())
            prev = npos / len(y)
            if npos < 2 or npos == len(y):
                # degenerate label: cannot CV/train -> NaN PR-AUC; constant column.
                pra = float("nan")
                ctp = None if dry_run else np.full(len(ct_ids), prev, dtype=np.float64)
                print(f"  [degenerate] {lab:40s} npos={npos}")
            else:
                pra, _ = BEP.home_prauc(
                    X, y, home_cfg,
                    groups=groups if strategy == "group_kfold" else None)
                sc, clf = BEP.fit_full(X, y, home_cfg)
                ctp = None if dry_run else BEP.apply_probe(sc, clf, Xct)
                print(f"  {lab:42s} prev={prev:.3f}  home5f-PRAUC={pra:.3f}")
            if not dry_run:
                prob_cols.append(ctp.astype(np.float32))
            ct_mention = (float((ctp >= 0.5).mean())
                          if (not dry_run and ctp is not None) else float("nan"))
            rows.append({
                "key": key,
                "label": lab,
                "source_dataset": tag,
                "prevalence": prev,
                "npos": npos,
                "prauc": pra,
                "pass_floor": bool(pra >= BEP.RELIABILITY_FLOOR) if pra == pra else False,
                "is_dup_of_18": BEP.DUP_OF_18.get(key, ""),
                "ct_mention_rate": ct_mention,
                "display": BEP.DISPLAY.get(key, ""),
            })

    if dry_run:
        print(f"\n[dry-run] OK: fit {len(rows)} HOME probes "
              f"({sum(1 for r in rows if r['prauc'] == r['prauc'])} non-degenerate). "
              "Deferred: train apply + npz write (needs train .pt).")
        return rows, None

    probs = np.stack(prob_cols, axis=1)  # (n_train_studies, L)
    keys = np.array([r["key"] for r in rows])
    labels_arr = np.array([r["label"] for r in rows])
    source_arr = np.array([r["source_dataset"] for r in rows])
    prauc_arr = np.array([r["prauc"] for r in rows], dtype=np.float64)
    prev_arr = np.array([r["prevalence"] for r in rows], dtype=np.float64)
    pass_arr = np.array([r["pass_floor"] for r in rows], dtype=bool)
    dup_arr = np.array([r["is_dup_of_18"] for r in rows])
    mention_arr = np.array([r["ct_mention_rate"] for r in rows], dtype=np.float64)

    np.savez(
        out_npz,
        ids=np.array(ct_ids),
        keys=keys,                    # tag::label (globally unique) — same order as VAL
        labels=labels_arr,            # raw home label name
        probs=probs,                  # (n_train, L) presence probabilities, float32
        prauc=prauc_arr,              # per-label HOME 5-fold PR-AUC (identical to VAL)
        prevalence=prev_arr,          # per-label HOME prevalence (identical to VAL)
        source_dataset=source_arr,    # radchest / inhouse
        pass_floor=pass_arr,          # PR-AUC >= 0.40 (identical to VAL)
        is_dup_of_18=dup_arr,         # "" or the existing-18 label (identical to VAL)
        ct_mention_rate=mention_arr,  # frac of TRAIN studies with prob>=0.5 (train-specific)
        reliability_floor=np.float64(BEP.RELIABILITY_FLOOR),
    )
    print(f"\nwrote {out_npz}  ({probs.shape[0]} studies x {probs.shape[1]} labels)")

    with open(BEP.OUT_DIR / "ext_labels_rows_train.json", "w") as f:
        json.dump(rows, f, indent=2)
    return rows, ct_ids


def main():
    ap = argparse.ArgumentParser(
        description="Apply the HOME-trained ext presence probe to TRAIN seed "
                    "COLIPRI features (zero-shot, no leakage).")
    ap.add_argument("--train-pt", default=str(TRAIN_PT),
                    help="Train seed COLIPRI cache (torch dict; embeddings[N,768], "
                         "ids[N]=train_*.nii.gz). Default: %(default)s")
    ap.add_argument("--out", default=str(OUT_NPZ),
                    help="Output ext npz (record.load_ext-compatible). "
                         "Default: %(default)s")
    ap.add_argument("-n", "--dry-run", action="store_true",
                    help="Fit HOME probes only (validate imports + fit) without the "
                         "train .pt; do not apply or write the npz.")
    a = ap.parse_args()
    build(Path(a.train_pt), Path(a.out), dry_run=a.dry_run)


if __name__ == "__main__":
    main()
