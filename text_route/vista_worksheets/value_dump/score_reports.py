#!/usr/bin/env python3
"""RadBERT-18 macro/micro-F1 vs GT for any reports dir (writer.py / eval_lora_gate
output: valid_*.json with a 'report' field). CPU, offline. Comparable to the paper
arms since headline radbert_macro_f1 == _vs_gt for this cohort.
Usage: score_reports.py <reports_dir> [model_name]"""
import sys, os, json, glob, csv
sys.path.insert(0, "/workspace/code/evaluation/metrics")
import numpy as np
from radbert_f1 import load_radbert_classifier, predict_labels, CT_RATE_LABELS
from sklearn.metrics import f1_score

rdir = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(rdir.rstrip("/"))
CKPT = "/workspace/checkpoints/RadBertClassifier.pth"
GTCSV = "/workspace/data/ct_rate/reports/valid_predicted_labels.csv"

gt = {r["VolumeName"]: [int(r[l]) for l in CT_RATE_LABELS] for r in csv.DictReader(open(GTCSV))}
texts, Y, miss = [], [], 0
for p in sorted(glob.glob(os.path.join(rdir, "valid_*.json"))):
    d = json.load(open(p))
    v = d.get("VolumeName") or (os.path.basename(p)[:-5] + ".nii.gz")
    if v not in gt:
        miss += 1; continue
    texts.append(d.get("report") or d.get("text") or "")
    Y.append(gt[v])
Y = np.array(Y)
print(f"[{name}] scoring {len(texts)} reports ({miss} unmatched)")
model, tok = load_radbert_classifier(CKPT, device="cpu")
pred, _ = predict_labels(texts, model, tok, device="cpu", batch_size=32)
ma = f1_score(Y, pred, average="macro", zero_division=0)
mi = f1_score(Y, pred, average="micro", zero_division=0)
pc = f1_score(Y, pred, average=None, zero_division=0)
print(f"\n{name}:  macro {ma:.3f}   micro {mi:.3f}   (n={len(texts)})")
print("ref: raw 0.335 | prompt 0.385 | imaging 0.443 | fixed-raw 0.510 | value-dump 0.549\n")
for j, l in enumerate(CT_RATE_LABELS):
    print(f"  {l:32s} {pc[j]:.3f}")
out = {"model": name, "n": len(texts), "radbert_macro_f1": float(ma), "radbert_micro_f1": float(mi),
       **{f"radbert_f1_{CT_RATE_LABELS[j]}": float(pc[j]) for j in range(18)}}
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{name}_scored.json")
json.dump(out, open(dst, "w"), indent=2)
print(f"\n-> {dst}")
