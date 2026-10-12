#!/usr/bin/env python3
"""Structured-record builder — fuse MeasureCT geometry rows with COLIPRI 18-label
probabilities into one JSON object per volume, with a per-item `reportable` flag.

The record has TWO channels (kept separate on purpose):
  * items[]           : measurable, mask-backed findings. Geometry sets the VALUE;
                        the crosswalked COLIPRI prob gates PRESENCE (reportability.py).
  * sections_present  : the diffuse/textural COLIPRI labels with no measurable proxy
                        (emphysema, atelectasis, calcification, ...) — presence-only,
                        prob-gated by per-label reliability.

The provenance gate is inherited for free: every geometry row carries
provenance='mask-geometry', so items[] is provenance-clean by construction.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MB = os.path.join(HERE, "..", "..", "shared", "segmentation_toolbox")
sys.path.insert(0, MB)
sys.path.insert(0, HERE)
import geometry_driver as drv                     # noqa: E402
import reportability as R                          # noqa: E402

COLIPRI_NPZ = os.path.join(HERE, "..", "probes", "results", "probe_pooled_colipri-crm.npz")
# lanes measured in v1.  FIX 2026-08-02: frontier types (pulmonary_artery /
# lymph_node / cyst / focal_lesion / mass) come from the 'voxtell' lane
# (voxtell_*.nii.gz masks the unified run wrote), NOT the native 'vessel'/'lymph_node'
# lanes, which read TS/out-of-band mask names that were never written.
V1_ROI = {"aorta", "effusion", "nodule", "voxtell"}
# geometry extras worth carrying into the record per type (position etc.)
CARRY_EXTRA = ["laterality", "location", "third", "peripheral_central", "sphericity",
               "volume_mm3", "volume_ml", "short_mm", "feret3d_mm", "dims_mm", "measure_kind", "mask_ref",
               # nodule characterization (nodule_char.characterize_nodule; needs CT HU)
               "type", "solid_core_diameter_mm", "margin", "spiculated", "solidity",
               "mean_hu", "calcified"]


def load_colipri(npz_path: str = COLIPRI_NPZ) -> tuple[dict, list]:
    """VolumeName -> {label: prob}, plus the ordered label list."""
    d = np.load(npz_path, allow_pickle=True)
    labels = [str(x) for x in d["labels"]]
    probs, ids = d["probs"], [str(x) for x in d["ids"]]
    out = {vid: {labels[j]: float(probs[i, j]) for j in range(len(labels))}
           for i, vid in enumerate(ids)}
    return out, labels


# ----- EXPANDED (ext) presence labels: RadChest92 + INHOUSE87 transfer probe --------------
# UNSCORED report-enrichment signals (no CT-RATE GT — never enter the scored benchmark).
# Surface-set = pass_floor OR home PR-AUC >= EXT_MIN_PRAUC, and NOT a semantic dup of the 18.
import re as _re
EXT_NPZ = os.path.join(HERE, "..", "probes", "results", "probe_pooled_colipri-crm_ext.npz")
EXT_MIN_PRAUC = 0.30
_EXT_PHRASE = {          # label stem (after '::') -> clean radiological phrase
    "devices__cvc": "central venous catheter", "coronary_artery_disease": "coronary artery disease",
    "heart__coronary_atherosclerosis": "coronary artery disease", "pacemaker_or_defib": "cardiac pacemaker / defibrillator",
    "devices__pacemaker_or_icd": "cardiac pacemaker / defibrillator", "postsurgical": "post-surgical changes",
    "vessels__aortic_atherosclerosis": "aortic atherosclerosis", "cancer_lung": "findings suspicious for lung malignancy",
    "catheter_or_port": "vascular catheter / port", "interstitial_lung_disease": "interstitial lung disease",
    "fibrosis_lung": "pulmonary fibrosis", "groundglass": "ground-glass opacity", "lung_resection": "prior lung resection",
    "chest_tube": "chest tube", "calcification_other": "calcification", "lungs__covid19": "viral (COVID-19-pattern) pneumonia",
    "pneumothorax": "pneumothorax", "devices__ett": "endotracheal tube", "calcification_vascular": "vascular calcification",
    "transplant": "transplant", "sternotomy": "median sternotomy", "heart_valve_replacement": "prosthetic heart valve",
    "arthritis": "degenerative osseous changes", "atherosclerosis": "atherosclerosis", "cabg": "coronary artery bypass grafts",
    "nodule__mass": "pulmonary mass", "mass_lung": "pulmonary mass", "devices__ng_tube": "nasogastric tube",
    "breast__implants": "breast implant", "tracheal_tube": "tracheostomy tube", "infection_lung": "pulmonary infection",
    "honeycombing": "honeycombing", "nodulegr1cm": "pulmonary nodule", "devices__chest_tube": "chest tube",
    "devices__valve_replacement": "prosthetic heart valve", "pulmonary_edema": "pulmonary edema", "reticulation": "reticular opacities",
    "pleura__pneumothorax": "pneumothorax", "scarring_lung": "pulmonary scarring", "gi_tube": "gastrointestinal tube",
    "lesion_extrapulmonary": "extrapulmonary lesion", "airspace_disease": "airspace disease",
}
_EXT_REGION = [   # first regex match on the stem wins
    (r"device|cvc|catheter|port|pacemaker|defib|icd|tube|valve|sternotomy|resection|transplant|postsurgical|cabg|implant", "DEVICES / SUPPORT"),
    (r"extrapulmonary|arthritis|osseous|\bbone", "UPPER ABDOMEN / OTHER"),
    (r"pneumothorax", "PLEURA"),
    (r"coronary|pericard|cardiac", "HEART & PERICARDIUM"),
    (r"aort|atheroscler|calcification", "AORTA & CORONARIES"),
    (r"lung|pulmonar|interstitial|fibros|groundglass|glass|opacit|covid|infection|honeycomb|nodule|mass|edema|reticul|scarring|airspace", "LUNGS"),
]


def _ext_lane(key: str) -> tuple[str, str]:
    stem = key.split("::")[-1]
    phrase = _EXT_PHRASE.get(stem, stem.replace("__", " ").replace("_", " "))
    for pat, reg in _EXT_REGION:
        if _re.search(pat, stem, _re.I):
            return "* " + phrase, reg
    return "* " + phrase, "UPPER ABDOMEN / OTHER"


def load_ext(npz_path: str = EXT_NPZ):
    """(per-volume {key: prob}, {key: (pr_auc, phrase, region)}) for the surface-set."""
    if not os.path.isfile(npz_path):
        return {}, {}
    d = np.load(npz_path, allow_pickle=True)
    keys = [str(x) for x in d["keys"]]; pa = d["prauc"]; pf = d["pass_floor"]
    dup = [str(x) for x in d["is_dup_of_18"]]; ids = [str(x) for x in d["ids"]]; probs = d["probs"]
    sel = [i for i in range(len(keys)) if (pf[i] or pa[i] >= EXT_MIN_PRAUC) and dup[i] in ("", "None", "nan", "-")]
    lanes = {keys[i]: (float(pa[i]),) + _ext_lane(keys[i]) for i in sel}
    per = {vid: {keys[i]: float(probs[j, i]) for i in sel} for j, vid in enumerate(ids)}
    return per, lanes


def build_record(volume: str, mask_dir: str, colipri: dict, *, roi=V1_ROI,
                 flags=None, ct_path=None, ext=None, ext_lanes=None) -> dict:
    """One structured record for `volume`. `colipri` = {label: prob} for this volume
    (may be {} if the classifier has no prediction).  `ct_path` = co-registered CT
    NIfTI; when present, nodule_char runs (type/margin/spiculated/HU) and the VoxTell
    organ lanes gate on their TS organ masks."""
    rows = drv.measure_volume(volume, mask_dir, roi_types=set(roi), aorta_method="inscribed",
                              per_station=True, ct_path=ct_path)
    items = []
    for k, r in enumerate(rows):
        ft = r["finding_type"]
        clabel = R.CROSSWALK.get(ft)
        prob = colipri.get(clabel) if clabel else None
        reportable, reason = R.is_reportable_item(r, prob, flags=flags)
        item = {
            "item_id": f"{ft}#{k}",
            "finding_type": ft,
            "colipri_label": clabel,
            "size_mm": round(float(r.get("size_mm") or 0.0), 1),
            "provenance": r.get("provenance", "mask-geometry"),
            "classifier_prob": round(prob, 3) if prob is not None else None,
            "reportable": reportable,
            "reason": reason if reportable else None,
            "reason_omitted": None if reportable else reason,
        }
        for key in CARRY_EXTRA:
            if key in r and r[key] not in ("", None):
                item[key] = round(r[key], 2) if isinstance(r[key], float) else r[key]
        items.append(item)

    # FIX #1: collapse a nodule FLOOD (>K reportable nodules) into dominant + one
    # summary item so the writer receives dominant+summary, not 100+ lines.  Raw
    # geometry rows are untouched; only the non-dominant reportable nodules are
    # re-flagged and a synthetic summary appended.
    R.summarize_nodules(items)

    # diffuse/textural sections = COLIPRI labels not handled as measurable items
    sections = {}
    for label, prob in (colipri or {}).items():
        if label in R.MEASURABLE_LABELS:
            continue
        ok, why = R.is_reportable_section(label, prob)
        sections[label] = {"prob": round(prob, 3), "reportable": ok, "reason": why}

    # EXPANDED (ext) labels — UNSCORED enrichment; each gated by its own home PR-AUC,
    # carries the rendered phrase/region so the writer just prints it.
    for key, (pr_auc, phrase, region) in (ext_lanes or {}).items():
        prob = (ext or {}).get(key)
        ok, why = R.is_reportable_section(key, prob, pr_auc=pr_auc)
        sections[key] = {"prob": round(prob, 3) if prob is not None else None, "reportable": ok,
                         "reason": why, "ext_phrase": phrase, "ext_region": region, "ext": True}

    return {
        "VolumeName": volume,
        "findings_classifier": {k: round(v, 3) for k, v in (colipri or {}).items()},
        "items": items,
        "sections_present": sections,
        "n_reportable_items": sum(i["reportable"] for i in items),
        "n_reportable_sections": sum(s["reportable"] for s in sections.values()),
    }


def _read_manifest(path):
    import csv
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# module-level globals for the worker pool (COLIPRI dict is read-only, shared via fork)
_COLIPRI = None
_OUTDIR = None
_EXT = None
_EXT_LANES = None


def _build_one(row):
    v, md = row["VolumeName"], row["mask_dir"]
    if not os.path.isdir(md):
        return (v, None, "no mask_dir")
    try:
        rec = build_record(v, md, _COLIPRI.get(v, {}), ct_path=row.get("nifti_path") or None,
                           ext=(_EXT or {}).get(v), ext_lanes=_EXT_LANES)
    except Exception as e:
        return (v, None, str(e).splitlines()[-1][:120])
    stem = v[:-7] if v.endswith(".nii.gz") else v   # NLST VolumeName has no extension
    json.dump(rec, open(os.path.join(_OUTDIR, stem + ".json"), "w"), indent=2, default=str)
    return (v, rec["n_reportable_items"], rec["n_reportable_sections"])


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Build structured records for a manifest.")
    ap.add_argument("--manifest", default=os.path.join(MB, "data", "ts_manifest.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "records"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=16, help="parallel record builders (1 = sequential)")
    ap.add_argument("--colipri-npz", default=COLIPRI_NPZ,
                    help="COLIPRI probability npz. Use the TRAIN shim "
                         "(data/cohorts/train_colipri_shim.npz) for train records — the default "
                         "val probe is the test-set oracle and must not gate train records.")
    ap.add_argument("--ext-npz", default=EXT_NPZ,
                    help="Expanded (device/comorbidity) enrichment npz. Use the TRAIN cache "
                         "(results/probe_pooled_colipri-crm_ext_train.npz) for train records; "
                         "the default is the VAL 1,564-study zero-shot transfer.")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global _COLIPRI, _OUTDIR, _EXT, _EXT_LANES
    _COLIPRI, labels = load_colipri(a.colipri_npz)
    _EXT, _EXT_LANES = load_ext(a.ext_npz)
    _OUTDIR = a.out
    print(f"[colipri] {len(_COLIPRI)} volumes x {len(labels)} labels | ext surface labels: {len(_EXT_LANES)}", flush=True)
    rows = [r for r in _read_manifest(a.manifest) if os.path.isdir(r["mask_dir"])]
    if a.limit:
        rows = rows[:a.limit]
    import time
    t0 = time.time(); n_written = 0
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as p:
            for i, (v, ni, ns) in enumerate(p.imap_unordered(_build_one, rows, chunksize=1), 1):
                if ni is None:
                    print(f"  [FAIL] {v}: {ns}", flush=True)
                else:
                    n_written += 1
                if i % 10 == 0 or i == len(rows):
                    print(f"  {i}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    else:
        for r in rows:
            v, ni, ns = _build_one(r)
            if ni is None:
                print(f"  [FAIL] {v}: {ns}", flush=True)
            else:
                n_written += 1
    print(f"WROTE {n_written} records -> {a.out}  ({time.time()-t0:.0f}s, {a.workers} workers)", flush=True)


if __name__ == "__main__":
    main()
