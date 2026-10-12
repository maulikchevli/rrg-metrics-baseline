#!/usr/bin/env python3
"""Retrieval-augmented few-shot exemplars — pull REAL CT-RATE *training* reports
whose finding-profile matches the current case, to teach the writer CT-RATE house
style. Matched on the 18 COLIPRI labels (train_predicted_labels.csv shares the exact
label set with our classifier), so exemplars are case-appropriate AND diverse.

Numbers in exemplars are masked (digits -> '#') so no real measurement can leak into
the prompt for the model to copy — style is preserved, values are not.
"""
from __future__ import annotations
import os, re, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RPT = "/workspace/data/ct_rate/reports/train_reports.csv"
LAB = "/workspace/data/ct_rate/reports/train_predicted_labels.csv"

# the 18 labels in train_predicted_labels.csv column order (== COLIPRI order)
LABELS = ["Medical material", "Arterial wall calcification", "Cardiomegaly",
          "Pericardial effusion", "Coronary artery wall calcification", "Hiatal hernia",
          "Lymphadenopathy", "Emphysema", "Atelectasis", "Lung nodule", "Lung opacity",
          "Pulmonary fibrotic sequela", "Pleural effusion", "Mosaic attenuation pattern",
          "Peribronchial thickening", "Consolidation", "Bronchiectasis",
          "Interlobular septal thickening"]

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_cache = None


def _mask_numbers(text: str) -> str:
    """Replace every digit run with '#', so a measurement like '12 mm' -> '## mm'.
    Keeps phrasing/units (style) while making the value uncopyable."""
    return _NUM.sub(lambda m: "#" * len(m.group(0)), str(text or "")).strip()


def _load():
    global _cache
    if _cache is not None:
        return _cache
    # labels -> (N,18) binary matrix + aligned VolumeName list
    lab_rows = list(csv.DictReader(open(LAB, newline="")))
    vols = [r["VolumeName"] for r in lab_rows]
    M = np.array([[1 if str(r.get(l, "0")).strip() in ("1", "1.0", "True") else 0
                   for l in LABELS] for r in lab_rows], dtype=np.int8)
    # reports keyed by VolumeName
    rep = {}
    for r in csv.DictReader(open(RPT, newline="")):
        rep[r["VolumeName"]] = (r.get("Findings_EN", ""), r.get("Impressions_EN", ""))
    _cache = (vols, M, rep)
    return _cache


def record_profile(record: dict) -> np.ndarray:
    """18-dim binary target vector = labels that are REPORTABLE in this record
    (measurable items' crosswalked labels + reportable diffuse sections)."""
    active = set()
    for it in record.get("items", []):
        if it.get("reportable") and it.get("colipri_label"):
            active.add(it["colipri_label"])
    # map measurable finding_types with no colipri_label onto their label
    ft2lab = {"pleural_effusion": "Pleural effusion", "pericardial_effusion": "Pericardial effusion",
              "nodule": "Lung nodule", "lymph_node": "Lymphadenopathy"}
    for it in record.get("items", []):
        if it.get("reportable"):
            l = ft2lab.get(it["finding_type"])
            if l:
                active.add(l)
    for label, s in record.get("sections_present", {}).items():
        if s.get("reportable"):
            active.add(label)
    return np.array([1 if l in active else 0 for l in LABELS], dtype=np.int8)


def retrieve(record: dict, k: int = 3) -> list[dict]:
    """Top-k training reports by Jaccard on the 18-label profile, with light
    diversity (skip a candidate whose label set duplicates one already chosen)."""
    vols, M, rep = _load()
    t = record_profile(record)
    if t.sum() == 0:
        # normal case: rank by "most normal" (fewest positive labels) so exemplars
        # are genuinely negative-template reports, not arbitrary ties at jaccard 0.
        jac = -M.sum(1).astype(float)
    else:
        inter = (M & t).sum(1)
        union = (M | t).sum(1)
        jac = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    order = np.argsort(-jac)
    out, seen_sets = [], set()
    for idx in order:
        v = vols[idx]
        fnd, imp = rep.get(v, ("", ""))
        if not fnd or len(fnd) < 40:
            continue
        key = tuple(M[idx].tolist())
        if key in seen_sets:
            continue
        seen_sets.add(key)
        out.append({"VolumeName": v, "jaccard": float(jac[idx]),
                    "findings": _mask_numbers(fnd), "impression": _mask_numbers(imp)})
        if len(out) >= k:
            break
    return out


def _clip(s, n):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n].rsplit(" ", 1)[0] + " ..."


def format_exemplars(exs: list[dict], max_find=700, max_imp=300) -> str:
    if not exs:
        return ""
    blocks = []
    for i, e in enumerate(exs, 1):
        blocks.append(f"EXAMPLE {i} (real CT-RATE report, numbers masked as #, for STYLE only):\n"
                      f"FINDINGS:\n{_clip(e['findings'], max_find)}\n"
                      f"IMPRESSION:\n{_clip(e['impression'], max_imp)}")
    return "\n\n".join(blocks)


if __name__ == "__main__":
    import json, glob, sys
    recs = sorted(glob.glob(os.path.join(HERE, "records", "*.json")))[:2]
    for p in recs:
        rec = json.load(open(p))
        exs = retrieve(rec, k=3)
        print(f"\n### {rec['VolumeName']}  profile={[LABELS[i] for i,v in enumerate(record_profile(rec)) if v]}")
        for e in exs:
            print(f"  match jac={e['jaccard']:.2f} {e['VolumeName']}: {e['findings'][:160]}...")
