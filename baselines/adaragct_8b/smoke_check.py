"""Env/decoding check: our run of the official generator on the authors' own released CT-RATE embeddings vs their
released predictions (results/adaragct_8b/infer_step_2000.jsonl), same volumes. Greedy decoding, but fp16 + different
GPU/kernels (theirs: B200) can flip near-ties, so the criterion is a tolerance, not exact equality:
  pass iff <= 5% empty outputs AND (>= 30% identical reports OR (median similarity to the released report of the same
  volume >= 0.6 AND that similarity exceeds the similarity to other volumes' released reports by >= 0.05)).
A wrong prompt, projector, adapter or retrieval index breaks volume-specificity and fails the last condition.
    python smoke_check.py --run-dir DIR --released results/adaragct_8b/infer_step_2000.jsonl --out DIR/smoke.json
"""
import argparse
import difflib
import glob
import json
import random
import re
import statistics
import sys
from pathlib import Path


def first_sentence(t):
    return re.split(r"(?<=[.!?])\s", t.strip(), maxsplit=1)[0] if t.strip() else ""


def sim(a, b):
    return difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--released", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rel = {}
    for line in open(a.released):
        r = json.loads(line)
        rel[r["image"]] = r
    ours = {}
    for p in glob.glob(f"{a.run_dir}/parts/*.raw.jsonl"):
        for line in open(p):
            r = json.loads(line)
            ours[r["VolumeName"]] = r
    vols = sorted(v for v in ours if v in rel)
    if not vols:
        sys.exit("no overlapping volumes")
    rng = random.Random(0)
    m, sh, ex, fs, emp, rc = [], [], 0, 0, 0, []
    for v in vols:
        o, r = ours[v]["report"], rel[v]["generated_text"].strip()
        emp += not o
        ex += o == r
        fs += first_sentence(o) == first_sentence(r)
        m.append(sim(o, r))
        u = rng.choice([x for x in vols if x != v]) if len(vols) > 1 else v
        sh.append(sim(o, rel[u]["generated_text"]))
        rc.append((ours[v].get("retrieval_count", 0), rel[v]["retrieval_count"]))
    n = len(vols)
    res = {"n": n, "identical": ex / n, "first_sentence_identical": fs / n, "empty": emp / n,
           "median_sim_same_volume": statistics.median(m), "mean_sim_same_volume": statistics.mean(m),
           "mean_sim_other_volume": statistics.mean(sh),
           "mean_retrievals_ours": statistics.mean(x for x, _ in rc), "mean_retrievals_released": statistics.mean(y for _, y in rc)}
    margin = res["mean_sim_same_volume"] - res["mean_sim_other_volume"]
    res["passed"] = bool(res["empty"] <= 0.05 and (res["identical"] >= 0.3 or (res["median_sim_same_volume"] >= 0.6 and margin >= 0.05)))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    if not res["passed"]:
        print("SMOKE FAILED: the env does not reproduce the released AdaRAG-CT predictions; generation jobs are blocked")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
