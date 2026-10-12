#!/usr/bin/env python3
"""Literal value-dump baseline: emit '<label> is present.' for every CT-RATE
probe label with prob>=0.5, using RadBERT's exact 18 label names, then score
with RadBERT-18 vs GT. Tests whether a faithful worksheet-value dump recovers
the linear-probe ceiling (0.531) that the prose `raw` template loses (0.335)."""
import sys, os, json, csv, time
sys.path.insert(0, "/workspace/code/evaluation/metrics")
import numpy as np
from radbert_f1 import load_radbert_classifier, predict_labels, CT_RATE_LABELS
from sklearn.metrics import f1_score

NPZ = "/workspace/code/text_route/probes/results/probe_pooled_colipri-crm.npz"
GTCSV = "/workspace/data/ct_rate/reports/valid_predicted_labels.csv"
CKPT = "/workspace/checkpoints/RadBertClassifier.pth"
OUT = "/workspace/code/text_route/vista_worksheets/value_dump"
THR = 0.5

z = np.load(NPZ, allow_pickle=True)
ids = [str(x) for x in z["ids"]]
probs = z["probs"]                      # (1564,18)
tgt_npz = z["targets"].astype(int)      # (1564,18) probe's GT
labels = [str(x) for x in z["labels"]]
assert labels == CT_RATE_LABELS, "label order mismatch!"

# pipeline GT (the --labels-csv the paper arms scored against)
gt_csv_map = {}
with open(GTCSV) as f:
    r = csv.DictReader(f)
    for row in r:
        gt_csv_map[row["VolumeName"]] = [int(row[l]) for l in CT_RATE_LABELS]
tgt_csv = np.array([gt_csv_map.get(i, [0]*18) for i in ids], dtype=int)
n_csv_hit = sum(i in gt_csv_map for i in ids)
print(f"aligned {n_csv_hit}/{len(ids)} ids to pipeline GT csv; npz-vs-csv GT agreement: "
      f"{(tgt_npz==tgt_csv).mean():.4f}")

# ---- build value-dump reports (present-only, affirmative, exact label names) ----
present = (probs >= THR).astype(int)
os.makedirs(OUT+"/reports", exist_ok=True)
texts = []
for k, vid in enumerate(ids):
    pos = [CT_RATE_LABELS[j] for j in range(18) if present[k, j]]
    body = " ".join(f"{l} is present." for l in pos) if pos else "No acute cardiopulmonary abnormality."
    rep = f"FINDINGS:\n{body}\n"
    texts.append(rep)
    open(f"{OUT}/reports/{vid[:-7]}.txt", "w").write(rep)
print(f"built {len(texts)} value-dump reports -> {OUT}/reports")

# ---- RadBERT extract ----
t = time.time()
model, tok = load_radbert_classifier(CKPT, device="cpu")
pred, pprob = predict_labels(texts, model, tok, device="cpu", batch_size=32)
print(f"RadBERT extracted {pred.shape} in {time.time()-t:.1f}s")

def scores(pred, gt, tag):
    ma = f1_score(gt, pred, average="macro", zero_division=0)
    mi = f1_score(gt, pred, average="micro", zero_division=0)
    pc = f1_score(gt, pred, average=None, zero_division=0)
    return {"tag": tag, "macro_f1": float(ma), "micro_f1": float(mi),
            "per_class": {CT_RATE_LABELS[j]: float(pc[j]) for j in range(18)}}

out = {}
# theoretical ceiling = probe's thresholded preds vs GT (what 0.531 was)
out["ceiling_probe_thr0.5_vs_npzGT"] = scores(present, tgt_npz, "probe@0.5 vs npzGT")
out["ceiling_probe_thr0.5_vs_csvGT"] = scores(present, tgt_csv, "probe@0.5 vs csvGT")
# the actual value-dump (RadBERT round-trip) vs both GTs
out["valuedump_radbert_vs_npzGT"] = scores(pred, tgt_npz, "valuedump vs npzGT")
out["valuedump_radbert_vs_csvGT"] = scores(pred, tgt_csv, "valuedump vs csvGT")
# how faithfully did RadBERT re-extract our explicit statements? (pred vs present)
out["radbert_extraction_fidelity_vs_input"] = scores(pred, present, "radbert-extract vs dumped-present")

json.dump(out, open(f"{OUT}/valuedump_metrics.json", "w"), indent=2)

print("\n================  VALUE-DUMP BASELINE RESULTS  ================")
for k in ["ceiling_probe_thr0.5_vs_npzGT", "valuedump_radbert_vs_npzGT",
          "valuedump_radbert_vs_csvGT", "radbert_extraction_fidelity_vs_input"]:
    s = out[k]
    print(f"{s['tag']:34s}  macro {s['macro_f1']:.3f}   micro {s['micro_f1']:.3f}")
print("\nReference arms (vs GT):  raw 0.335 | prompt 0.385 | imaging-v3 0.443 | probe 0.531")
print("\nPer-class (value-dump vs npzGT | ceiling | prompt-arm):")
prm = json.load(open("/workspace/code/runs/results/metrics/symbolic_vista_prompt_metrics.json"))
prm = {k[11:]: v for k, v in prm.items() if k.startswith("radbert_f1_") and "vs_gt" not in k}
vd = out["valuedump_radbert_vs_npzGT"]["per_class"]; ce = out["ceiling_probe_thr0.5_vs_npzGT"]["per_class"]
for L in CT_RATE_LABELS:
    print(f"  {L:32s} {vd[L]:6.3f} | {ce[L]:6.3f} | {prm.get(L,0):6.3f}")
