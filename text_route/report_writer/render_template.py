#!/usr/bin/env python3
"""Deterministic, LLM-free renderer — turns a structured record into an
organ-by-organ CT-RATE-style report. Serves two roles:
  1. a working end-to-end baseline (the `+reportability-filter` ablation column,
     zero API cost);
  2. the number-integrity ground truth (every mm here traces to a mask row).

Reportable abnormal items are described WITH their number + lobe; measured-and-
normal structures render their canonical negation sentence (matching CT-RATE's
~63% negation-template style); un-measured / un-classified structures are omitted.
"""
from __future__ import annotations
import reportability as R


def _mm(x):
    if x is None:                       # a finding with no derived size (e.g. summarised group)
        return "an indeterminate size"  # never crash the number-safe template fallback
    return f"{float(x):g} mm"


def _lobe(item):
    lat = item.get("laterality", ""); loc = item.get("location", "")
    return " ".join(p for p in [lat, loc] if p) or "lung"


# reportable-item -> one Findings sentence
def _item_sentence(it):
    t, s = it["finding_type"], it.get("size_mm")
    if t == "nodule":
        loc = _lobe(it); extra = it.get("peripheral_central", "")
        tail = f", {extra}" if extra else ""
        return f"A pulmonary nodule measuring {_mm(s)} is seen in the {loc}{tail}."
    if t == "mass":
        return f"A pulmonary mass measuring {_mm(s)} is seen in the {_lobe(it)}."
    if t == "lymph_node":
        return f"An enlarged mediastinal lymph node measuring {_mm(s)} in short axis is present."
    if t == "pleural_effusion":
        lat = it.get("laterality", ""); vml = it.get("volume_ml")
        vol = f" (approximately {float(vml):g} mL)" if vml else ""
        side = f"{lat} " if lat else ""
        return f"{side.capitalize()}pleural effusion is present, up to {_mm(s)} in thickness{vol}."
    if t == "pericardial_effusion":
        return f"Pericardial effusion measuring {_mm(s)} in thickness is present."
    if t == "aorta":
        return f"The thoracic aorta is dilated, measuring {_mm(s)}."
    if t == "pulmonary_artery":
        return f"The main pulmonary artery is dilated, measuring {_mm(s)}."
    if t in ("cyst", "focal_lesion"):
        return f"A {t.replace('_', ' ')} measuring {_mm(s)} is noted (recommend correlation)."
    return f"A {t} measuring {_mm(s)} is present."


SECTION_SENTENCE = {
    "Emphysema": "Emphysematous changes are present.",
    "Atelectasis": "Atelectasis is noted.",
    "Lung opacity": "Parenchymal opacity is present.",
    "Consolidation": "Consolidation is present.",
    "Pulmonary fibrotic sequela": "Fibrotic sequelae are noted.",
    "Bronchiectasis": "Bronchiectasis is present.",
    "Peribronchial thickening": "Peribronchial thickening is noted.",
    "Mosaic attenuation pattern": "Mosaic attenuation is present.",
    "Interlobular septal thickening": "Interlobular septal thickening is noted.",
    "Arterial wall calcification": "Aortic wall calcification is present.",
    "Coronary artery wall calcification": "Coronary artery calcification is present.",
    "Cardiomegaly": "The cardiac silhouette is enlarged.",
    "Hiatal hernia": "A hiatal hernia is present.",
    "Medical material": "Medical material is present.",
}


def render(record: dict) -> dict:
    items = record["items"]
    secs = record["sections_present"]
    rep_items = [i for i in items if i["reportable"]]
    rep_secs = [l for l, s in secs.items() if s["reportable"]]
    have = {i["finding_type"] for i in rep_items}

    findings, impression = [], []

    # --- lungs / parenchyma ---
    lung_secs = [l for l in rep_secs if l in
                 ("Emphysema", "Atelectasis", "Lung opacity", "Consolidation",
                  "Pulmonary fibrotic sequela", "Bronchiectasis", "Peribronchial thickening",
                  "Mosaic attenuation pattern", "Interlobular septal thickening")]
    for it in [i for i in rep_items if i["finding_type"] in ("nodule", "mass")]:
        findings.append(_item_sentence(it)); impression.append(_item_sentence(it))
    for l in lung_secs:
        findings.append(SECTION_SENTENCE.get(l, f"{l} is present.")); impression.append(SECTION_SENTENCE[l])
    if not any(i["finding_type"] in ("nodule", "mass") for i in rep_items) and not lung_secs:
        findings.append(R.NEGATIONS["parenchyma"])

    # --- pleura ---
    if "pleural_effusion" in have:
        for it in [i for i in rep_items if i["finding_type"] == "pleural_effusion"]:
            findings.append(_item_sentence(it)); impression.append(_item_sentence(it))
    elif any(i["finding_type"] == "pleural_effusion" for i in items):
        findings.append(R.NEGATIONS["pleural_effusion"])

    # --- mediastinum / heart / vessels ---
    for it in [i for i in rep_items if i["finding_type"] == "lymph_node"]:
        findings.append(_item_sentence(it)); impression.append(_item_sentence(it))
    if "lymph_node" not in have and any(i["finding_type"] == "lymph_node" for i in items):
        findings.append(R.NEGATIONS["lymph_node"])

    for it in [i for i in rep_items if i["finding_type"] in ("aorta", "pulmonary_artery")]:
        findings.append(_item_sentence(it)); impression.append(_item_sentence(it))
    if "aorta" not in have and any(i["finding_type"] == "aorta" for i in items):
        findings.append(R.NEGATIONS["aorta"])

    for l in ("Arterial wall calcification", "Coronary artery wall calcification", "Cardiomegaly"):
        if l in rep_secs:
            findings.append(SECTION_SENTENCE[l]); impression.append(SECTION_SENTENCE[l])
    if "Cardiomegaly" not in rep_secs and "Cardiomegaly" in secs:
        findings.append(R.NEGATIONS["heart"])

    if "pericardial_effusion" in have:
        for it in [i for i in rep_items if i["finding_type"] == "pericardial_effusion"]:
            findings.append(_item_sentence(it)); impression.append(_item_sentence(it))
    elif any(i["finding_type"] == "pericardial_effusion" for i in items):
        findings.append(R.NEGATIONS["pericardial_effusion"])

    # --- remaining sections (upper abdomen / material / hernia) ---
    for l in ("Hiatal hernia", "Medical material"):
        if l in rep_secs:
            findings.append(SECTION_SENTENCE[l]); impression.append(SECTION_SENTENCE[l])

    if not impression:
        impression.append("No acute cardiopulmonary abnormality.")

    findings_text = " ".join(findings)
    impression_text = "\n".join(f"- {s}" for s in impression)
    return {
        "VolumeName": record["VolumeName"],
        "findings": findings_text,
        "impression": impression_text,
        "report": f"FINDINGS:\n{findings_text}\n\nIMPRESSION:\n{impression_text}\n",
    }


if __name__ == "__main__":
    import argparse, json, os, glob
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=os.path.join(os.path.dirname(__file__), "records"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "reports_template"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    n = 0
    for p in sorted(glob.glob(os.path.join(a.records, "*.json"))):
        rec = json.load(open(p))
        rep = render(rec)
        open(os.path.join(a.out, os.path.basename(p)[:-5] + ".txt"), "w").write(rep["report"])
        json.dump(rep, open(os.path.join(a.out, os.path.basename(p)), "w"), indent=2)
        n += 1
    print(f"WROTE {n} deterministic reports -> {a.out}")
