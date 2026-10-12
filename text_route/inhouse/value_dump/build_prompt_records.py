#!/usr/bin/env python3
"""Build PROMPT-arm fixed records = existing in-house test records with the (empty)
classifier block POPULATED from the 87-label probe, at the exact value-dump
operating point (per-class 5-fold OOF macro-F1-optimal thresholds, leakage-safe,
macro 24.2).  This is the in-house port of the CT-RATE prompt fix
(text_route/vista_worksheets/value_dump/build_fixed_records.py) — except the in-house test
records had findings_classifier={} (BUG B), so here we POPULATE it, not just
re-threshold it.

For each test record we set:
  - findings_classifier = {label: prob}       for all 87 labels (so the CLASSIFIER
    block in build_informed_worksheet lists every label with its probability)
  - sections_present[label] = {prob, reportable}  ONLY for present labels, so the
    worksheet's `✓present` tag (writer.py ~line 619: `label in present`) fires for
    exactly the value-dump present-set — the LLM then writes German prose for them.
Geometry `items` (mask sizes) are left untouched — the LLM fuses both blocks.

Usage:  build_prompt_records.py            # writes data/records_inhouse_test_fixed/
"""
import os, csv, json, glob, copy
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

MS = "/workspace/code/shared/segmentation_inhouse"
POOL = "/workspace/data/inhouse_probe/pools/colipri-crm_inhouse.npz"
SRC = f"/workspace/code/text_route/inhouse/data/records_inhouse_test"
OUT = f"/workspace/code/text_route/inhouse/data/records_inhouse_test_fixed"

# ---- probe (identical load + OOF thresholding to build_valuedump.py = 24.2) ----
z = np.load(POOL, allow_pickle=True)
P, Y = z["probe"], z["labels"].astype(int)
ids = [str(x) for x in z["ids"]]; labs = [str(x) for x in z["label_columns"]]

test_acc = {os.path.basename(p)[:-5] for p in glob.glob(f"{SRC}/*.json")}
idx = [i for i, a in enumerate(ids) if a in test_acc]
ids = [ids[i] for i in idx]; P, Y = P[idx], Y[idx]
pos_in_pool = {a: i for i, a in enumerate(ids)}

grid = np.arange(0.02, 0.99, 0.02); present = np.zeros_like(Y)
for tr, te in KFold(5, shuffle=True, random_state=0).split(P):
    for j in range(len(labs)):
        f = [f1_score(Y[tr, j], (P[tr, j] >= t).astype(int), zero_division=0) for t in grid]
        present[te, j] = (P[te, j] >= grid[int(np.argmax(f))]).astype(int)
print(f"operating point: macro {f1_score(Y,present,average='macro',zero_division=0)*100:.1f} "
      f"micro {f1_score(Y,present,average='micro',zero_division=0)*100:.1f}  (n={len(ids)})")

# ---- write records with a populated classifier block ----------------------------
os.makedirs(OUT, exist_ok=True)
n = 0; n_present = []; n_skip = 0
for p in sorted(glob.glob(f"{SRC}/*.json")):
    acc = os.path.basename(p)[:-5]
    if acc not in pos_in_pool:          # no probe row for this scan → leave classifier empty
        n_skip += 1
        rec = json.load(open(p))
        json.dump(rec, open(f"{OUT}/{os.path.basename(p)}", "w"), ensure_ascii=False)
        continue
    i = pos_in_pool[acc]
    rec = copy.deepcopy(json.load(open(p)))
    rec["findings_classifier"] = {labs[j]: round(float(P[i, j]), 3) for j in range(len(labs))}
    sp = rec.setdefault("sections_present", {})
    k = 0
    for j in range(len(labs)):
        if present[i, j]:
            sp[labs[j]] = {"prob": round(float(P[i, j]), 3), "reportable": True, "reason": "probe-oof"}
            k += 1
    rec["n_reportable_sections"] = int(rec.get("n_reportable_sections", 0)) + k
    json.dump(rec, open(f"{OUT}/{os.path.basename(p)}", "w"), ensure_ascii=False)
    n += 1; n_present.append(k)

print(f"wrote {n} classifier-populated records (+{n_skip} pass-through) -> {OUT}")
print(f"mean {np.mean(n_present):.1f} ✓present labels/record  (min {min(n_present)}, max {max(n_present)})")
