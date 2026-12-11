#!/usr/bin/env python3
"""Test worksheets for the in-house fine-tuned writer with the classifier block from the probe fitted on the in-house
TRAINING split (fit_probe.py on emb/train_ras.pt; thresholds = per-class F1 optimum on training out-of-fold predictions).
Same writing rule as runs/symbolic_zfix/inhouse/_build_prompt_records_zfix.py (the stored records_test_fixed), only
the probabilities and thresholds change:
  findings_classifier = {label: prob} for all 87 labels
  sections_present[label] = {prob, reportable: True, reason}   for labels with prob >= the label's threshold
  n_reportable_sections += number of those labels
A scan without a probe row is passed through unchanged (as stored).

    python3 build_ft_records.py --probe probe/probe_inhouse.npz --thr probe/thresholds.json --out records_test_fixed_trainprobe
"""
import argparse
import copy
import glob
import json
import os

import numpy as np

SRC = "/workspace/code/runs/symbolic_zfix/inhouse/records_test_v2"
STORED = "/workspace/code/runs/symbolic_zfix/inhouse/records_test_fixed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", required=True)
    ap.add_argument("--thr", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reason", default="probe-train")
    a = ap.parse_args()
    z = np.load(a.probe, allow_pickle=True)
    ids = [str(x) for x in z["ids"]]; P = z["probs"]; labs = [str(x) for x in z["labels"]]
    thr = json.load(open(a.thr))
    stored_labels = list(json.load(open(sorted(glob.glob(f"{STORED}/*.json"))[0]))["findings_classifier"])
    if labs != stored_labels:
        raise SystemExit("probe labels differ from the stored worksheets' 87 labels (names or order)")
    pos = {k: i for i, k in enumerate(ids)}
    tmp = a.out.rstrip("/") + ".partial"
    os.makedirs(tmp, exist_ok=True)
    n = n_skip = 0; k_all = []
    for p in sorted(glob.glob(f"{SRC}/*.json")):
        acc = os.path.basename(p)[:-5]
        rec = copy.deepcopy(json.load(open(p)))
        if acc in pos:
            i = pos[acc]
            rec["findings_classifier"] = {labs[j]: round(float(P[i, j]), 3) for j in range(len(labs))}
            sp = rec.setdefault("sections_present", {}); k = 0
            for j, lab in enumerate(labs):
                if P[i, j] >= thr[lab]:
                    sp[lab] = {"prob": round(float(P[i, j]), 3), "reportable": True, "reason": a.reason}
                    k += 1
            rec["n_reportable_sections"] = int(rec.get("n_reportable_sections", 0)) + k
            n += 1; k_all.append(k)
        else:
            n_skip += 1
        json.dump(rec, open(os.path.join(tmp, os.path.basename(p)), "w"), ensure_ascii=False)
    if os.path.isdir(a.out):
        raise SystemExit(f"{a.out} exists")
    os.replace(tmp, a.out)
    info = {"n_populated": n, "n_pass_through": n_skip, "mean_present": float(np.mean(k_all)) if k_all else None,
            "probe": os.path.abspath(a.probe), "thresholds": os.path.abspath(a.thr), "src": SRC}
    json.dump(info, open(a.out.rstrip("/") + ".stamp.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
