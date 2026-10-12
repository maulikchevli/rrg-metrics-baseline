#!/usr/bin/env python3
"""Expanded-label presence probe for the MeasureCT report writer (GPU-free).

Trains per-label L2-logistic-regression probes on the HOME-dataset cached
COLIPRI-CRM features (RadChestCT 92 labels, in-house "in-house" 87 labels), records
each label's home-dataset held-out PR-AUC (its reliability) + prevalence, then
applies every trained probe zero-shot to OUR CT-RATE cached COLIPRI features for
the SAME 1,564 one-recon-per-study set the MeasureCT records use.

Why this is honest:
  * Cohorts are DISJOINT (radchest∩ctrate = inhouse∩ctrate = 0 ids), so applying a
    home-trained probe to CT-RATE is a genuine zero-shot transfer, no leakage.
  * The expanded labels have NO CT-RATE ground truth. The CT-RATE outputs are
    therefore UNSCORED presence signals for report enrichment only. They must
    NEVER enter the scored CT-RATE size/findings benchmark. Reliability is
    reported ONLY on the home held-out set (with the caveat of a cross-dataset
    performance drop).

Reproduces the training protocol of ``linear_probe_ctrate.py`` /
``probe_eval.py`` (raw un-standardized COLIPRI embeddings match probe_bench's
authoritative leakage-free pools) EXCEPT that the task explicitly asked for
StandardScaler + class_weight=balanced, so this builder standardizes per fold.
CV strategy per home dataset mirrors probe_bench's cross-dataset pipeline:
  * RadChestCT: plain ``kfold`` (ids are one-per-volume; no patient grouping).
  * in-house:        ``group_kfold`` over the cached patient ``groups`` field.

Outputs (into results/):
  * probe_pooled_colipri-crm_ext.npz  -- ids(1564), labels, probs(1564xL),
       prauc, prevalence, source_dataset, pass_floor, is_dup_of_18, ct_mention_rate
  * ext_labels_report.md              -- reliability report + curated surface set
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/workspace/code/baselines/ct_chat_merlin")

import probe_eval as PE  # noqa: E402
from ctrate_recon_dedup import lowest_recon_indices  # noqa: E402

EMB_DIR = Path("/workspace/data/inhouse_probe/embeddings")
OUT_DIR = HERE / "results"
RELIABILITY_FLOOR = 0.40
SEED = 42

# The existing 18 scored CT-RATE labels (do not re-surface these via the probe).
EXISTING_18 = [
    "Medical material", "Arterial wall calcification", "Cardiomegaly",
    "Pericardial effusion", "Coronary artery wall calcification", "Hiatal hernia",
    "Lymphadenopathy", "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
    "Pulmonary fibrotic sequela", "Pleural effusion", "Mosaic attenuation pattern",
    "Peribronchial thickening", "Consolidation", "Bronchiectasis",
    "Interlobular septal thickening",
]

# Expanded labels that are EXACT / near-exact semantic duplicates of one of the
# existing 18 CT-RATE labels. Kept in the artifact (computing broadly is free)
# but marked so the writer/merge does not double-surface a concept already
# scored. Value = the existing-18 label it duplicates. Conservative: only
# clear same-finding synonyms, NOT related-but-distinct findings (e.g. in-house
# valve_calcifications is NOT a dup of coronary-artery-wall-calcification).
DUP_OF_18 = {
    # --- RadChestCT ---
    "radchest::atelectasis": "Atelectasis",
    "radchest::emphysema": "Emphysema",
    "radchest::pleural_effusion": "Pleural effusion",
    "radchest::pericardial_effusion": "Pericardial effusion",
    "radchest::bronchiectasis": "Bronchiectasis",
    "radchest::cardiomegaly": "Cardiomegaly",
    "radchest::hernia": "Hiatal hernia",
    "radchest::consolidation": "Consolidation",
    "radchest::nodule_lung": "Lung nodule",
    "radchest::opacity": "Lung opacity",
    "radchest::septal_thickening": "Interlobular septal thickening",
    "radchest::bronchial_wall_thickening": "Peribronchial thickening",
    "radchest::lymphadenopathy_mediastinal": "Lymphadenopathy",
    "radchest::calcification_cardiac": "Coronary artery wall calcification",
    # --- in-house ---
    "inhouse::lungs__atelectasis": "Atelectasis",
    "inhouse::lungs__consolidation": "Consolidation",
    "inhouse::pleura__effusion": "Pleural effusion",
    "inhouse::heart__pericardial_effusion": "Pericardial effusion",
    "inhouse::bronchi__bronchiectasis": "Bronchiectasis",
    "inhouse::heart__cardiomegaly": "Cardiomegaly",
    "inhouse::mediastinum__hiatal_hernia": "Hiatal hernia",
    "inhouse::nodule__solid": "Lung nodule",
    "inhouse::mediastinum__lymphadenopathy": "Lymphadenopathy",
    "inhouse::ild__septal_thickening": "Interlobular septal thickening",
    "inhouse::bronchi__peribronchial_thickening": "Peribronchial thickening",
    "inhouse::ild__mosaic_attenuation": "Mosaic attenuation pattern",
    "inhouse::lungs__emphysema_centrilobular": "Emphysema",
    "inhouse::lungs__emphysema_paraseptal": "Emphysema",
    "inhouse::lungs__ground_glass_opacity": "Lung opacity",
}

# Human-readable display names for a curated set of clinically-real expanded
# labels (used only for the report; the artifact stores the raw label key).
DISPLAY = {
    "radchest::pneumothorax": "Pneumothorax",
    "radchest::pulmonary_edema": "Pulmonary edema",
    "radchest::pneumonia": "Pneumonia",
    "radchest::groundglass": "Ground-glass opacity",
    "radchest::fibrosis_lung": "Pulmonary fibrosis",
    "radchest::scarring_lung": "Lung scarring",
    "radchest::mass_lung": "Lung mass",
    "radchest::cancer_lung": "Lung cancer (suspected)",
    "radchest::atherosclerosis": "Atherosclerosis",
    "radchest::coronary_artery_disease": "Coronary artery disease",
    "radchest::arthritis": "Arthritis (spine/joint)",
    "radchest::interstitial_lung_disease": "Interstitial lung disease",
    "radchest::calcification_vascular": "Vascular calcification",
    "radchest::calcification_other": "Calcification (other)",
    "radchest::catheter_or_port": "Catheter / port",
    "radchest::pacemaker_or_defib": "Pacemaker / defibrillator",
    "radchest::chest_tube": "Chest tube",
    "radchest::gi_tube": "GI / feeding tube",
    "radchest::tracheal_tube": "Tracheal / ET tube",
    "radchest::stent": "Stent",
    "radchest::clip": "Surgical clip",
    "radchest::sternotomy": "Sternotomy",
    "radchest::cabg": "CABG",
    "radchest::lung_resection": "Lung resection",
    "radchest::postsurgical": "Postsurgical change",
    "radchest::fracture": "Fracture",
    "radchest::granuloma": "Granuloma",
    "radchest::pleural_thickening": "Pleural thickening",
    "radchest::reticulation": "Reticulation",
    "radchest::honeycombing": "Honeycombing",
    "radchest::tree_in_bud": "Tree-in-bud",
    "radchest::mucous_plugging": "Mucous plugging",
    "radchest::cavitation": "Cavitation",
    "radchest::air_trapping": "Air trapping",
    "radchest::cyst": "Cyst",
    "radchest::breast_implant": "Breast implant",
    "inhouse::devices__cvc": "Central venous catheter (CVC)",
    "inhouse::devices__ett": "Endotracheal tube (ETT)",
    "inhouse::devices__ng_tube": "Nasogastric tube (NG)",
    "inhouse::devices__chest_tube": "Chest tube",
    "inhouse::devices__pacemaker_or_icd": "Pacemaker / ICD",
    "inhouse::devices__valve_replacement": "Valve replacement",
    "inhouse::vessels__aortic_atherosclerosis": "Aortic atherosclerosis",
    "inhouse::vessels__aortic_aneurysm": "Aortic aneurysm",
    "inhouse::heart__coronary_atherosclerosis": "Coronary atherosclerosis",
    "inhouse::heart__valve_calcifications": "Valve calcification",
    "inhouse::heart__pulmonary_hypertension": "Pulmonary hypertension",
    "inhouse::nodule__mass": "Pulmonary mass",
    "inhouse::nodule__ground_glass": "Ground-glass nodule",
    "inhouse::nodule__part_solid": "Part-solid nodule",
    "inhouse::lungs__pulmonary_edema": "Pulmonary edema",
    "inhouse::lungs__covid19": "COVID-19 pattern",
    "inhouse::lungs__calcification": "Pulmonary calcification",
    "inhouse::lungs__crazy_paving": "Crazy-paving",
    "inhouse::bronchi__mucous_plugging": "Mucous plugging",
    "inhouse::bronchi__tree_in_bud": "Tree-in-bud",
    "inhouse::pleura__thickening": "Pleural thickening",
    "inhouse::pleura__pneumothorax": "Pneumothorax",
    "inhouse::pleura__plaques": "Pleural plaques",
    "inhouse::mediastinum__mass": "Mediastinal mass",
    "inhouse::bones__fracture_rib_or_clavicle": "Rib / clavicle fracture",
    "inhouse::bones__fracture_spine": "Spine fracture",
    "inhouse::bones__arthritis": "Arthritis",
    "inhouse::bones__osteopenia": "Osteopenia",
    "inhouse::bones__sternotomy": "Sternotomy",
    "inhouse::bones__osteolytic_lesions": "Osteolytic lesion",
    "inhouse::bones__osteosclerotic_lesions": "Osteosclerotic lesion",
    "inhouse::ild__reticulation": "Reticulation",
    "inhouse::neck__goiter": "Goiter",
    "inhouse::neck__thyroid_nodule": "Thyroid nodule",
    "inhouse::abdomen__liver_cyst": "Liver cyst",
    "inhouse::abdomen__liver_mass": "Liver mass",
    "inhouse::abdomen__steatosis": "Hepatic steatosis",
    "inhouse::abdomen__splenomegaly": "Splenomegaly",
}


def load_home(tag: str):
    o = torch.load(EMB_DIR / f"colipri-crm_{tag}.pt", map_location="cpu",
                   weights_only=False)
    X = o["embeddings"].numpy().astype(np.float64)
    Y = o["labels"].numpy().astype(np.float64)
    labels = [str(c) for c in o["label_columns"]]
    groups = o.get("groups")
    if groups is not None:
        groups = list(groups)
    return X, Y, labels, groups


def home_prauc(X, y, cfg: PE.ProbeConfig, groups=None):
    """5-fold pooled out-of-fold PR-AUC for a single binary label."""
    Y1 = y.reshape(-1, 1)
    probs = PE.pool_predictions(X, Y1, cfg, groups=groups).numpy()[:, 0]
    tgt = torch.from_numpy(Y1).float()
    pr = PE._average_precision_per_class(
        torch.from_numpy(probs.reshape(-1, 1)).float(), tgt)[0]
    return float(pr), probs


def fit_full(X, y, cfg: PE.ProbeConfig):
    """Fit one probe on ALL home data (scaler + logreg) for CT-RATE transfer."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(X) if cfg.standardize else None
    Xf = sc.transform(X) if sc is not None else X
    clf = LogisticRegression(C=cfg.C, max_iter=cfg.max_iter,
                             class_weight=cfg.class_weight)
    clf.fit(Xf, y.astype(int))
    return sc, clf


def apply_probe(sc, clf, Xct):
    Xf = sc.transform(Xct) if sc is not None else Xct
    pos = list(clf.classes_).index(1)
    return clf.predict_proba(Xf)[:, pos]


def main():
    os.environ.setdefault("MPLCONFIGDIR",
                          os.environ.get("TMPDIR", "/tmp") + "/mpl")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Task asks for StandardScaler + class_weight=balanced explicitly.
    cfg = PE.ProbeConfig(strategy="kfold", folds=5, seed=SEED, C=1.0,
                         standardize=True, class_weight="balanced")

    # --- CT-RATE target features, deduped to the 1,564 record studies -------
    oct = torch.load(EMB_DIR / "colipri-crm_ctrate.pt", map_location="cpu",
                     weights_only=False)
    ct_ids_all = [str(i) for i in oct["ids"]]
    keep = lowest_recon_indices(ct_ids_all)
    ct_ids = [ct_ids_all[j] for j in keep]
    Xct = oct["embeddings"].numpy().astype(np.float64)[keep]
    assert len(ct_ids) == 1564, f"expected 1564 studies, got {len(ct_ids)}"

    rows = []            # per-label metadata
    prob_cols = []       # per-label CT-RATE probability vector (1564,)

    for tag, strategy in (("radchest", "kfold"), ("inhouse", "group_kfold")):
        X, Y, labels, groups = load_home(tag)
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
                # degenerate label: cannot CV/train meaningfully -> record NaN,
                # still emit a constant-prevalence CT-RATE column for completeness.
                pra = float("nan")
                ctp = np.full(len(ct_ids), prev, dtype=np.float64)
                print(f"  [degenerate] {lab:40s} npos={npos}")
            else:
                pra, _ = home_prauc(X, y, home_cfg,
                                    groups=groups if strategy == "group_kfold" else None)
                sc, clf = fit_full(X, y, home_cfg)
                ctp = apply_probe(sc, clf, Xct)
                print(f"  {lab:42s} prev={prev:.3f}  home5f-PRAUC={pra:.3f}")
            prob_cols.append(ctp.astype(np.float32))
            ct_mention = float((ctp >= 0.5).mean())  # rough CT-RATE positive rate
            rows.append({
                "key": key,
                "label": lab,
                "source_dataset": tag,
                "prevalence": prev,
                "npos": npos,
                "prauc": pra,
                "pass_floor": bool(pra >= RELIABILITY_FLOOR) if pra == pra else False,
                "is_dup_of_18": DUP_OF_18.get(key, ""),
                "ct_mention_rate": ct_mention,
                "display": DISPLAY.get(key, ""),
            })

    probs = np.stack(prob_cols, axis=1)  # (1564, L)
    keys = np.array([r["key"] for r in rows])
    labels_arr = np.array([r["label"] for r in rows])
    source_arr = np.array([r["source_dataset"] for r in rows])
    prauc_arr = np.array([r["prauc"] for r in rows], dtype=np.float64)
    prev_arr = np.array([r["prevalence"] for r in rows], dtype=np.float64)
    pass_arr = np.array([r["pass_floor"] for r in rows], dtype=bool)
    dup_arr = np.array([r["is_dup_of_18"] for r in rows])
    mention_arr = np.array([r["ct_mention_rate"] for r in rows], dtype=np.float64)

    out_npz = OUT_DIR / "probe_pooled_colipri-crm_ext.npz"
    np.savez(
        out_npz,
        ids=np.array(ct_ids),
        keys=keys,                    # tag::label (globally unique)
        labels=labels_arr,            # raw home label name
        probs=probs,                  # (1564, L) presence probabilities
        prauc=prauc_arr,              # per-label HOME 5-fold PR-AUC
        prevalence=prev_arr,          # per-label HOME prevalence
        source_dataset=source_arr,    # radchest / inhouse
        pass_floor=pass_arr,          # PR-AUC >= 0.40
        is_dup_of_18=dup_arr,         # "" or the existing-18 label it duplicates
        ct_mention_rate=mention_arr,  # frac of 1564 CT-RATE studies with prob>=0.5
        reliability_floor=np.float64(RELIABILITY_FLOOR),
    )
    print(f"\nwrote {out_npz}  ({probs.shape[0]} studies x {probs.shape[1]} labels)")

    with open(OUT_DIR / "ext_labels_rows.json", "w") as f:
        json.dump(rows, f, indent=2)
    return rows, ct_ids


if __name__ == "__main__":
    main()
