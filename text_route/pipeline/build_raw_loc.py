"""Raw (template) symbolic arm WITH lobes: the original value_dump/build_fixed_raw.py renderer (full sentences, tuned per-class
section thresholds), copied verbatim, plus
  * each reportable lung section names its lobes, chosen from the per-lobe COLIPRI probe (lobe_probs_<split>.csv):
    lobes with p >= tau_class, else the single most likely lobe ("Atelectasis is present in the right lower lobe.")
  * optional nodule gate (--nod-gate T): a mask nodule stays reportable only if the probe's nodule probability for
    its lobe is >= T (nodules without a lobe are kept).

    python build_raw_loc.py --records <records dir> --probs lobe_probs_val.csv --out reports_raw_loc_val
           [--tau tau.json] [--nod-gate 0.3] [--calibrate lobe_probs_dev.csv]   # --calibrate: fit tau on dev, write tau.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "evaluation", "scores", "loc"))
from loc_extract import extract  # noqa: E402

csv.field_size_limit(10 ** 9)
LOBE_NAME = {"RUL": "right upper lobe", "RML": "right middle lobe", "RLL": "right lower lobe",
             "LUL": "left upper lobe", "LLL": "left lower lobe"}
SEC_CLASS = {"Emphysema": "EMPH", "Atelectasis": "ATF", "Pulmonary fibrotic sequela": "ATF",
             "Interlobular septal thickening": "ATF", "Lung opacity": "OPAC", "Consolidation": "OPAC",
             "Bronchiectasis": "BRON", "Peribronchial thickening": "BRON", "Mosaic attenuation pattern": "BRON"}

# ---- verbatim from /workspace/code/text_route/vista_worksheets/value_dump/build_fixed_raw.py ----
THR = {"Medical material": 0.76, "Arterial wall calcification": 0.57, "Cardiomegaly": 0.74,
       "Pericardial effusion": 0.78, "Coronary artery wall calcification": 0.57, "Hiatal hernia": 0.59,
       "Lymphadenopathy": 0.53, "Emphysema": 0.54, "Atelectasis": 0.57, "Lung nodule": 0.37, "Lung opacity": 0.50,
       "Pulmonary fibrotic sequela": 0.46, "Pleural effusion": 0.72, "Mosaic attenuation pattern": 0.72,
       "Peribronchial thickening": 0.66, "Consolidation": 0.66, "Bronchiectasis": 0.69,
       "Interlobular septal thickening": 0.66}
CT_RATE_LABELS = list(THR)
NEG = {"aorta": "The thoracic aorta is normal in caliber.", "pulmonary_artery": "The pulmonary artery is normal in caliber.",
       "heart": "The heart size is normal.", "pleural_effusion": "No pleural effusion.",
       "pericardial_effusion": "No pericardial effusion.",
       "lymph_node": "No pathologically enlarged mediastinal lymph nodes.", "nodule": "No suspicious pulmonary nodule.",
       "parenchyma": "The lung parenchyma is clear."}


def ss_full(l): return "Ground-glass opacity is present." if l == "Lung opacity" else f"{l} is present."
def _mm(x): return "an indeterminate size" if x is None else f"{float(x):g} mm"
def _lobe(it): return " ".join(p for p in [it.get("laterality") or "", it.get("location") or ""] if p) or "lung"


def _item_sentence(it):
    t, s = it["finding_type"], it.get("size_mm")
    if t == "nodule":
        ex = it.get("peripheral_central") or ""; tail = f", {ex}" if ex else ""
        return f"A pulmonary nodule measuring {_mm(s)} is seen in the {_lobe(it)}{tail}."
    if t == "mass": return f"A pulmonary mass measuring {_mm(s)} is seen in the {_lobe(it)}."
    if t == "lymph_node": return f"An enlarged mediastinal lymph node measuring {_mm(s)} in short axis is present."
    if t == "pleural_effusion":
        vml = it.get("volume_ml"); vol = f" (approximately {float(vml):g} mL)" if vml else ""
        side = (it.get("laterality") or ""); side = f"{side} " if side else ""
        return f"{side.capitalize()}pleural effusion is present, up to {_mm(s)} in thickness{vol}."
    if t == "pericardial_effusion": return f"Pericardial effusion measuring {_mm(s)} in thickness is present."
    if t == "aorta": return f"The thoracic aorta is dilated, measuring {_mm(s)}."
    if t == "pulmonary_artery": return f"The main pulmonary artery is dilated, measuring {_mm(s)}."
    return f"A {t} measuring {_mm(s)} is present."


LUNG = ("Emphysema", "Atelectasis", "Lung opacity", "Consolidation", "Pulmonary fibrotic sequela",
        "Bronchiectasis", "Peribronchial thickening", "Mosaic attenuation pattern", "Interlobular septal thickening")
# ---- end verbatim ----


def lobe_text(lobes):
    names = [f"the {LOBE_NAME[l]}" for l in sorted(lobes, key=list(LOBE_NAME).index)]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def pick(p: dict, tau: float) -> list:
    """lobes with p >= tau; if none, the single most likely lobe."""
    if not p:
        return []
    sel = [l for l, v in p.items() if v >= tau]
    return sel or [max(p, key=p.get)]


def render(rec, lobes_of, nod_gate=None, nodp=None):
    """build_fixed_raw.render(rec, full=True) + lobes on lung sections + optional nodule gate."""
    fc = rec["findings_classifier"]; items = rec["items"]
    rep_secs = {l for l in CT_RATE_LABELS if fc.get(l, 0.0) >= THR[l]}
    rep_items = [i for i in items if i.get("reportable")]
    if nod_gate is not None and nodp:
        rep_items = [i for i in rep_items if i["finding_type"] != "nodule" or i.get("location") not in nodp
                     or nodp[i["location"]] >= nod_gate]
    have = {i["finding_type"] for i in rep_items}
    SS = ss_full
    F, I = [], []
    lung = [l for l in LUNG if l in rep_secs]
    for it in [i for i in rep_items if i["finding_type"] in ("nodule", "mass")]:
        F.append(_item_sentence(it)); I.append(_item_sentence(it))
    for l in lung:
        lb = lobes_of(l)
        s = SS(l)[:-1] + f" in {lobe_text(lb)}." if lb else SS(l)
        F.append(s); I.append(s)
    if not any(i["finding_type"] in ("nodule", "mass") for i in rep_items) and not lung:
        F.append(NEG["parenchyma"])
    if "pleural_effusion" in have:
        for it in [i for i in rep_items if i["finding_type"] == "pleural_effusion"]: F.append(_item_sentence(it)); I.append(_item_sentence(it))
    elif any(i["finding_type"] == "pleural_effusion" for i in items): F.append(NEG["pleural_effusion"])
    for it in [i for i in rep_items if i["finding_type"] == "lymph_node"]: F.append(_item_sentence(it)); I.append(_item_sentence(it))
    if "lymph_node" not in have:
        if "Lymphadenopathy" in rep_secs: F.append("Lymphadenopathy is present."); I.append("Lymphadenopathy is present.")
        elif any(i["finding_type"] == "lymph_node" for i in items): F.append(NEG["lymph_node"])
    for it in [i for i in rep_items if i["finding_type"] in ("aorta", "pulmonary_artery")]: F.append(_item_sentence(it)); I.append(_item_sentence(it))
    if "aorta" not in have and any(i["finding_type"] == "aorta" for i in items): F.append(NEG["aorta"])
    for l in ("Arterial wall calcification", "Coronary artery wall calcification", "Cardiomegaly"):
        if l in rep_secs: F.append(SS(l)); I.append(SS(l))
    if "Cardiomegaly" not in rep_secs: F.append(NEG["heart"])
    if "pericardial_effusion" in have:
        for it in [i for i in rep_items if i["finding_type"] == "pericardial_effusion"]: F.append(_item_sentence(it)); I.append(_item_sentence(it))
    elif any(i["finding_type"] == "pericardial_effusion" for i in items): F.append(NEG["pericardial_effusion"])
    for l in ("Hiatal hernia", "Medical material"):
        if l in rep_secs: F.append(SS(l)); I.append(SS(l))
    if not I: I.append("No acute cardiopulmonary abnormality.")
    return f"FINDINGS:\n{' '.join(F)}\n\nIMPRESSION:\n" + "\n".join(f"- {s}" for s in I) + "\n"


def load_probs(path):
    P = defaultdict(lambda: defaultdict(dict))        # vol -> class -> lobe -> p
    for r in csv.DictReader(open(path)):
        if r["present"] == "1":
            for k, v in r.items():
                if k.startswith("p_"):
                    P[r["VolumeName"]][k[2:]][r["lobe"]] = float(v)
    return P


def calibrate(dev_probs, out_json):
    """tau per class maximizing lobe F1 on dev studies whose reference contains the class (localization given detection)."""
    P = load_probs(dev_probs)
    rep = {r["VolumeName"].replace(".nii.gz", ""): r["Findings_EN"]
           for r in csv.DictReader(open("/workspace/data/ct_rate/reports/dev_stratified_seed0_reports.csv", newline=""))}
    gold = {v: extract(rep[v]) for v in P if v in rep}
    tau = {}
    for c in sorted(set(SEC_CLASS.values()) | {"NOD"}):
        best = (0, 0.5)
        for t in [x / 100 for x in range(5, 95, 5)]:
            tp = fp = fn = 0
            for v, g in gold.items():
                G = {code for cc, lv, code in g.tuples if lv == "lobe" and cc == c}
                if not G:
                    continue
                S = set(pick(P[v][c], t))
                tp += len(G & S); fp += len(S - G); fn += len(G - S)
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            best = max(best, (f1, t))
        tau[c] = best[1]
        print(f"  tau[{c}] = {best[1]:.2f}  (dev lobe F1 given detection {100 * best[0]:.1f})")
    json.dump(tau, open(out_json, "w"), indent=1)
    return tau


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--probs", default=None)
    ap.add_argument("--no-lobes", action="store_true", help="orientation-fix only: render exactly build_fixed_raw.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tau", default=os.path.join(HERE, "tau.json"))
    ap.add_argument("--calibrate", default=None, help="dev lobe_probs csv: fit tau first")
    ap.add_argument("--nod-gate", type=float, default=None)
    a = ap.parse_args()
    tau = {} if a.no_lobes else (calibrate(a.calibrate, a.tau) if a.calibrate else json.load(open(a.tau)))
    P = {} if a.no_lobes else load_probs(a.probs)
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in sorted(glob.glob(os.path.join(a.records, "*.json"))):
        rec = json.load(open(p))
        v = os.path.basename(p)[:-5]
        pv = P.get(v, {})
        lob = (lambda l: []) if a.no_lobes else (lambda l: pick(pv.get(SEC_CLASS[l], {}), tau[SEC_CLASS[l]]))
        txt = render(rec, lob, a.nod_gate, pv.get("NOD"))
        open(os.path.join(a.out, f"{v}.txt"), "w").write(txt)
        rows.append((f"{v}.nii.gz", txt))
    with open(os.path.join(a.out, "reports.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["VolumeName", "generated_report"]); w.writerows(rows)
    print(f"wrote {len(rows)} reports -> {a.out}")


if __name__ == "__main__":
    main()
