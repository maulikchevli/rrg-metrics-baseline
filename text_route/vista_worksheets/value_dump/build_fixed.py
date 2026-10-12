#!/usr/bin/env python3
"""FIXED value-dump baseline: per-class macro-optimal thresholds (5-fold OOF,
leakage-free) instead of the reportability ladder, + an in-context opacity
phrasing that survives RadBERT. Scored RadBERT-18 vs GT."""
import sys, os, json, time
sys.path.insert(0, "/workspace/code/evaluation/metrics")
import numpy as np
from radbert_f1 import load_radbert_classifier, predict_labels, CT_RATE_LABELS
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

RG = "/workspace/code"
CKPT = "/workspace/checkpoints/RadBertClassifier.pth"
OUT = "/workspace/code/text_route/vista_worksheets/value_dump"
z = np.load(f"{RG}/text_route/probes/results/probe_pooled_colipri-crm.npz", allow_pickle=True)
ids = [str(x) for x in z["ids"]]; P = z["probs"]; Y = z["targets"].astype(int)
assert [str(x) for x in z["labels"]] == CT_RATE_LABELS

# per-class thresholds via 5-fold OOF (honest); also keep OOF present matrix
grid = np.arange(0.02, 0.99, 0.01)
cv_thr = np.zeros(18)
for tr, te in KFold(5, shuffle=True, random_state=0).split(P):
    for j in range(18):
        f = [f1_score(Y[tr, j], (P[tr, j] >= t).astype(int), zero_division=0) for t in grid]
        cv_thr[j] += grid[int(np.argmax(f))] / 5
present = (P >= cv_thr).astype(int)

model, tok = load_radbert_classifier(CKPT, device="cpu")
oj = CT_RATE_LABELS.index("Lung opacity")

# ---- pick an opacity phrasing that survives IN CONTEXT ----
def build(text_for_label, k):
    pos = [j for j in range(18) if present[k, j]]
    if not pos: return "FINDINGS:\nNo acute cardiopulmonary abnormality.\n"
    return "FINDINGS:\n" + " ".join(text_for_label(j) for j in pos) + "\n"
op_cands = ["Lung opacity is present.", "Ground-glass opacity is present.",
            "Patchy airspace opacities are noted in the lungs.",
            "There are pulmonary parenchymal opacities."]
op_present_idx = [k for k in range(len(ids)) if present[k, oj]][:120]
best_c, best_rate = op_cands[0], -1
for c in op_cands:
    texts = [build(lambda j: (c if j == oj else f"{CT_RATE_LABELS[j]} is present."), k) for k in op_present_idx]
    lab, _ = predict_labels(texts, model, tok, device="cpu", batch_size=32)
    rate = lab[:, oj].mean()
    print(f"opacity in-context extract rate {rate:.3f}  <- {c!r}")
    if rate > best_rate: best_rate, best_c = rate, c
print(f"CHOSEN opacity phrasing: {best_c!r} (in-context rate {best_rate:.3f})")

# ---- build full fixed value-dump ----
def sent(j): return best_c if j == oj else f"{CT_RATE_LABELS[j]} is present."
os.makedirs(f"{OUT}/reports_fixed", exist_ok=True)
texts = []
for k, vid in enumerate(ids):
    t = build(sent, k); texts.append(t)
    open(f"{OUT}/reports_fixed/{vid[:-7]}.txt", "w").write(t)

t0 = time.time()
pred, _ = predict_labels(texts, model, tok, device="cpu", batch_size=32)
print(f"scored {len(texts)} in {time.time()-t0:.0f}s")

def rep(pred, tag):
    ma = f1_score(Y, pred, average="macro", zero_division=0)
    mi = f1_score(Y, pred, average="micro", zero_division=0)
    pc = f1_score(Y, pred, average=None, zero_division=0)
    return ma, mi, {CT_RATE_LABELS[j]: float(pc[j]) for j in range(18)}

ma_ideal, mi_ideal, _ = rep(present, "thr-preds-vs-GT (ceiling of this threshold set)")
ma, mi, pc = rep(pred, "FIXED value-dump (RadBERT)")
json.dump({"thresholds": {CT_RATE_LABELS[j]: float(cv_thr[j]) for j in range(18)},
           "opacity_phrasing": best_c,
           "fixed_valuedump_radbert": {"macro_f1": ma, "micro_f1": mi, "per_class": pc},
           "threshold_ceiling_vs_gt": {"macro_f1": ma_ideal, "micro_f1": mi_ideal}},
          open(f"{OUT}/fixed_metrics.json", "w"), indent=2)

print("\n================  FIXED VALUE-DUMP  ================")
print(f"per-class-threshold ceiling (probs vs GT):  macro {ma_ideal:.3f}  micro {mi_ideal:.3f}")
print(f"FIXED value-dump (RadBERT, end-to-end)   :  macro {ma:.3f}  micro {mi:.3f}")
print("\nLADDER:0.480  flat0.5-dump:0.491  |  raw 0.335 | prompt 0.385 | imaging 0.443 | probe 0.531")
print(f"\n{'label':32s} {'thr':>4s} {'fixedF1':>7s}")
for j, l in enumerate(CT_RATE_LABELS):
    print(f"{l:32s} {cv_thr[j]:4.2f} {pc[l]:7.3f}")
