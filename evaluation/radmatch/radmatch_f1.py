"""RadMatch F1 on CT-RATE for the paper's Figure 2 (judge column), from radmatch_pairs.jsonl (score_radmatch.py).

F1 = harmonic mean of RadMatch's significant-finding recall (sRec: significant reference findings conveyed without a
major error, pooled over reports) and precision (sPrec: the candidate's significant findings matched without a major
error, pooled). 95% CIs from the same patient-level bootstrap as score_radmatch.py (B = 1,000, seed 20261007, patients
drawn with replacement with all their studies). Paired verdicts on the same resamples: each system vs the report of
another patient and vs our trained writer (-1 below, 0 level, +1 above).

    python3 radmatch_f1.py     -> runs/evaluation/radmatch/radmatch_f1_ctrate.json
"""
import collections
import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.environ.get("RADMATCH_RUN") or os.path.normpath(os.path.join(HERE, "../../runs/evaluation/radmatch"))
SEED, B = 20261007, 1000
CTRL, TW = "Report of another patient", os.environ.get("RADMATCH_TW", "Sym. trained writer")

rows = collections.defaultdict(dict)
for line in open(os.path.join(RUN, "radmatch_pairs.jsonl")):
    r = json.loads(line)
    if r.get("status") != "ok":
        continue
    f = r["findings"]["significant"]
    rows[r["system"]][r["study"]] = (f["reference_conveyed"], f["reference"], f["candidate_credited"], f["candidate"])
studies = sorted(rows[CTRL])
assert all(set(v) == set(studies) for v in rows.values()), "systems cover different studies"
pat = [re.sub(r"_[a-z]+$", "", s) for s in studies]
pats = sorted(set(pat))
idx = np.array([pats.index(p) for p in pat])
rng = np.random.default_rng(SEED)
W = np.stack([np.bincount(rng.integers(0, len(pats), len(pats)), minlength=len(pats))[idx] for _ in range(B)])
W = W.astype(float)


def f1(w, a):
    rec = (w @ a[:, 0]) / (w @ a[:, 1])
    pre = (w @ a[:, 2]) / (w @ a[:, 3])
    return 200 * rec * pre / (rec + pre)


res = {}
for s, d in rows.items():
    a = np.array([d[t] for t in studies], float)
    res[s] = (float(f1(np.ones(len(studies)), a)), f1(W, a))


def verdict(bs, ref):
    lo, hi = np.percentile(bs - res[ref][1], [2.5, 97.5])
    return -1 if hi < 0 else (1 if lo > 0 else 0)


out = {"_meta": {"metric": "RadMatch F1 = harmonic mean of sRec and sPrec (significant findings), x100",
                 "B": B, "seed": SEED, "studies": len(studies), "patients": len(pats)}}
for s, (pt, bs) in res.items():
    lo, hi = np.percentile(bs, [2.5, 97.5])
    out[s] = {"v": pt, "lo": float(lo), "hi": float(hi),
              "vs_control": None if s == CTRL else verdict(bs, CTRL),
              "vs_trained_writer": None if s == TW else verdict(bs, TW)}
p = os.path.join(RUN, "radmatch_f1_ctrate.json")
json.dump(out, open(p, "w"), indent=1)
for s in sorted(out, key=lambda k: -out[k]["v"] if k != "_meta" else 1e9):
    if s != "_meta":
        o = out[s]
        print(f"{s:26s} {o['v']:5.1f} [{o['lo']:5.1f}, {o['hi']:5.1f}]  vs other patient {o['vs_control']}  "
              f"vs writer {o['vs_trained_writer']}")
print("->", p)
