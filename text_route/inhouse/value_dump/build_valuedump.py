#!/usr/bin/env python3
"""in-house value-dump (raw, no report construction) — the CT-RATE fix, in-house edition.
Populate the (empty) classifier block from the existing 87-label in-house probe
(colipri-crm_inhouse.npz), threshold per-class (5-fold OOF, leakage-safe), and emit
one English affirmative statement per present label (the RATE judge answers the
same English yes/no questions, so English statements round-trip). Writes a RATE
arm CSV: rate_de/arms/symbolic_valuedump.csv (accnr, generated_report)."""
import os, csv, json, glob
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

MS = "/workspace/code/shared/segmentation_inhouse"
POOL = "/workspace/data/inhouse_probe/pools/colipri-crm_inhouse.npz"
QTL = "/workspace/code/runs/results/experiment_inhouse/inhouse_chest_ct_question_to_label.json"
ARM_CSV = f"/workspace/code/evaluation/inhouse_rate/arms/symbolic_valuedump.csv"

z = np.load(POOL, allow_pickle=True)
P, Y = z["probe"], z["labels"].astype(int)
ids = [str(x) for x in z["ids"]]; labs = [str(x) for x in z["label_columns"]]
q_by_label = {v: k for k, v in json.load(open(QTL)).items()}   # label -> question

# restrict to the symbolic test cohort
test_acc = {os.path.basename(p)[:-5] for p in glob.glob(f"/workspace/code/text_route/inhouse/data/records_inhouse_test/*.json")}
idx = [i for i, a in enumerate(ids) if a in test_acc]
ids = [ids[i] for i in idx]; P, Y = P[idx], Y[idx]

# per-class 5-fold OOF present-set (leakage-safe = the 24.2-macro operating point)
grid = np.arange(0.02, 0.99, 0.02); present = np.zeros_like(Y)
for tr, te in KFold(5, shuffle=True, random_state=0).split(P):
    for j in range(87):
        f = [f1_score(Y[tr, j], (P[tr, j] >= t).astype(int), zero_division=0) for t in grid]
        present[te, j] = (P[te, j] >= grid[int(np.argmax(f))]).astype(int)
print(f"macro {f1_score(Y,present,average='macro',zero_division=0)*100:.1f} "
      f"micro {f1_score(Y,present,average='micro',zero_division=0)*100:.1f}  (n={len(ids)})")

def statement(label):
    q = q_by_label.get(label, "").strip().rstrip("?").strip()
    for pre, repl in (("Is there any ", "There is "), ("Is there ", "There is "), ("Are there ", "There are ")):
        if q.lower().startswith(pre.lower()):
            return repl + q[len(pre):] + "."
    read = label.split("__")[-1].replace("_", " ")
    return read[0].upper() + read[1:] + " is present."

os.makedirs(os.path.dirname(ARM_CSV), exist_ok=True)
n_stmts = []
with open(ARM_CSV, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["accnr", "generated_report"])
    for i, acc in enumerate(ids):
        pos = [labs[j] for j in range(87) if present[i, j]]
        body = " ".join(statement(l) for l in pos) if pos else "No significant abnormality."
        w.writerow([acc, f"FINDINGS:\n{body}\n"])
        n_stmts.append(len(pos))
print(f"wrote {len(ids)} reports -> {ARM_CSV}  (mean {np.mean(n_stmts):.1f} findings/report)")
print("sample:", statement("pleura__effusion"), "|", statement("heart__coronary_atherosclerosis"))
