#!/usr/bin/env python3
"""Produce fixed records = same records, but diffuse-section `reportable` flags
recomputed with the tuned per-class thresholds (no hard-kill), + a Lymphadenopathy
section slot (its VISTA geometry lane is empty). Items/ext/probs untouched. The
informed worksheet's ✓present tags read these flags, so this flips the LLM's input
without editing report_generation. Usage: build_fixed_records.py <src_records_dir> <out_dir>"""
import sys, os, json, glob, copy
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

THR = {"Medical material":0.76,"Arterial wall calcification":0.57,"Cardiomegaly":0.74,
 "Coronary artery wall calcification":0.57,"Hiatal hernia":0.59,"Lymphadenopathy":0.53,
 "Emphysema":0.54,"Atelectasis":0.57,"Lung opacity":0.50,"Pulmonary fibrotic sequela":0.46,
 "Mosaic attenuation pattern":0.72,"Peribronchial thickening":0.66,"Consolidation":0.66,
 "Bronchiectasis":0.69,"Interlobular septal thickening":0.66}
DIFFUSE = [l for l in THR if l != "Lymphadenopathy"]

MEAS = {"Lung nodule":"nodule","Lymphadenopathy":"lymph_node",
        "Pleural effusion":"pleural_effusion","Pericardial effusion":"pericardial_effusion"}
def present_set(rec):
    """replicate writer.build_informed_worksheet ✓present logic (line ~619)."""
    sp = rec.get("sections_present", {})
    pres = {l for l, s in sp.items() if s.get("reportable")}
    rep_types = {i["finding_type"] for i in rec.get("items", []) if i.get("reportable")}
    out = set()
    for label in rec.get("findings_classifier", {}):
        if (label in pres) or (MEAS.get(label) in rep_types):
            out.add(label)
    return out

from collections import Counter
add, rem = Counter(), Counter()
n = 0
for p in sorted(glob.glob(f"{src}/*.json")):
    rec = json.load(open(p))
    fc = rec.get("findings_classifier", {})
    if not fc:  # skip non-record files (_summary etc.)
        continue
    old = present_set(rec)
    new = copy.deepcopy(rec)
    sp = new.setdefault("sections_present", {})
    for L in DIFFUSE:
        if L in fc:
            prob = fc[L]
            e = sp.get(L, {}); e.update({"prob": round(prob, 3), "reportable": bool(prob >= THR[L]), "reason": "tuned"})
            sp[L] = e
    # add Lymphadenopathy slot (empty geometry lane in VISTA)
    if "Lymphadenopathy" in fc:
        sp["Lymphadenopathy"] = {"prob": round(fc["Lymphadenopathy"], 3),
                                 "reportable": bool(fc["Lymphadenopathy"] >= THR["Lymphadenopathy"]),
                                 "reason": "tuned-slot"}
    newp = present_set(new)
    for L in newp - old: add[L] += 1
    for L in old - newp: rem[L] += 1
    json.dump(new, open(f"{out}/{os.path.basename(p)}", "w"))
    n += 1

print(f"wrote {n} fixed records -> {out}")
print("\nInformed-worksheet ✓present tag changes across the cohort:")
print(f"{'label':32s} {'+present':>8s} {'-present':>8s}")
for L in sorted(set(add) | set(rem), key=lambda x: -(add[x] + rem[x])):
    print(f"{L:32s} {add[L]:8d} {rem[L]:8d}")
