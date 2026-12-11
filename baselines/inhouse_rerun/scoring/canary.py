"""German RATE-87 judge canary (job scoring.canary_ih, run by score.sh before any in-house RATE-87 stage): stored in-house
reports of a stored arm go through exactly the RATE script the arms use (score.sh rate_script: imaging_ofix batch-8192
shim or the run_german_f1.sh) under a fresh dated stem, and the answers must reproduce that arm's stored RATE answers.

Mirrors runs/nvreason_ct_inhouse/canary.py (pipeline.sh:106-109; passed 2026-11-06 with agreement 0.9983): the first
N = 200 reports of the stored arm anat_noft_imgfix, compared on the 87-label question matrix of ci_inhouse_rate87 (the scorer) over the accnrs both runs answered; passes if >= 0.9 N reports are compared and the per-label agreement is >= 0.97
(temperature 0.1: nearly every answer repeats). Also recorded, not gated: agreement on the positive labels (|A and B| /
|A or B|) and the macro-F1 of both runs against gt_labels.csv on the sample (and its difference).

    canary.py make  --stem S --arms rate_de/arms --rate-out rate_de/rate_out --record <dir>/canary.json
    canary.py check --record <dir>/canary.json --script <run_german_f1.sh used> --out <dir>/result.json
    canary.py ok    --out <dir>/result.json --script <run_german_f1.sh the arms would use>   (done check: exit 0 = passed
                    with that script, unchanged)

Writes only new files: rate_de/arms/<S>.csv (refuses an existing one or an existing rate_out/rate_<S>) and the two JSONs.
A CT-FineBench canary is not run: it would need its own judge start (~10 min exclusive), and every CTFB stage already
fails on any judge error without caching a fallback answer (score_inhouse_arms.py / score_ctfb.py).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

SRC_SCRIPTS = Path("/workspace/code/runs/ci/scripts")
EXP = Path("/workspace/code/evaluation/results/experiment_inhouse")
Q2L = EXP / "inhouse_hospital_chest_ct_question_to_label.json"
GT = EXP / "gt_labels.csv"
SOURCE, N, MIN_AGREE, MIN_N_FRAC = "anat_noft_imgfix", 200, 0.97, 0.9
csv.field_size_limit(10 ** 9)


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, p)


def make(a):
    arms, rate_out = Path(a.arms), Path(a.rate_out)
    dst, out = arms / f"{a.stem}.csv", rate_out / f"rate_{a.stem}"
    if dst.exists() or out.exists():
        sys.exit(f"[canary] {dst} or {out} exists: the canary needs a fresh stem")
    with open(arms / f"{SOURCE}.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:N]
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["accnr", "generated_report"])
        w.writeheader()
        w.writerows({"accnr": r["accnr"], "generated_report": r["generated_report"]} for r in rows)
    try:
        os.link(tmp, dst)                         # never over an existing file
    finally:
        tmp.unlink(missing_ok=True)
    write_json(a.record, {"stem": a.stem, "source": SOURCE, "n": len(rows), "csv": str(dst), "csv_sha256": sha256(dst),
                          "rate_out": str(out), "stored": str(rate_out / f"rate_{SOURCE}/final_results.json"),
                          "time": time.strftime("%F %T")})
    print(f"[canary] {len(rows)} stored reports of {SOURCE} -> {dst}", flush=True)


def compare(new_final, old_final):
    """-> dict of agreement statistics (ci_inhouse_rate87._question_matrix on both, accnrs in both)"""
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(SRC_SCRIPTS))
    from ci_inhouse_rate87 import _macro_micro_pr, _question_matrix

    q2l = json.load(open(Q2L))
    labels = list(dict.fromkeys(q2l.values()))
    a, b = _question_matrix(new_final, q2l, labels), _question_matrix(old_final, q2l, labels)
    common = a.index.intersection(b.index)
    A, B = a.loc[common].values, b.loc[common].values
    pos_union = int(((A == 1) | (B == 1)).sum())
    res = {"n_judged": int(len(a)), "n_compared": int(len(common)), "agreement": float((A == B).mean()) if len(common) else 0.0,
           "positives_new": int(A.sum()), "positives_stored": int(B.sum()),
           "positive_agreement": float(((A == 1) & (B == 1)).sum() / pos_union) if pos_union else 1.0}
    gt = pd.read_csv(GT).set_index("accnr")[labels].astype(np.int8)
    g = gt.index.astype(str).intersection(common.astype(str))
    if len(g):
        ref = gt.loc[g].values
        fa = _macro_micro_pr(a.loc[g].values, ref)["macro_f1"]
        fb = _macro_micro_pr(b.loc[g].values, ref)["macro_f1"]
        res.update(n_gt=int(len(g)), macro_f1_new=100 * fa, macro_f1_stored=100 * fb, delta_macro_f1=100 * (fa - fb))
    return res


def check(a):
    rec = json.load(open(a.record))
    new = Path(rec["rate_out"]) / "final_results.json"
    out = {**rec, "script": a.script, "script_sha256": sha256(a.script) if Path(a.script).is_file() else None,
           "min_agreement": MIN_AGREE, "min_compared": MIN_N_FRAC * rec["n"], "time": time.strftime("%F %T")}
    reasons = []
    if not new.is_file():
        reasons.append(f"RATE wrote no answers for the canary ({new} missing; see rate_de/results/rate_{rec['stem']}.log)")
    else:
        out.update(compare(new, rec["stored"]))
        if out["n_compared"] < MIN_N_FRAC * rec["n"]:
            reasons.append(f"only {out['n_compared']} of {rec['n']} reports answered by both runs "
                           f"(need >= {MIN_N_FRAC * rec['n']:.0f})")
        if out["agreement"] < MIN_AGREE:
            reasons.append(f"per-label agreement {out['agreement']:.4f} < {MIN_AGREE} (margin "
                           f"{out['agreement'] - MIN_AGREE:+.4f})")
    out.update(passed=not reasons, reasons=reasons)
    write_json(a.out, out)
    if "agreement" in out:
        print(f"[canary] {out['n_judged']} judged, {out['n_compared']} compared with the stored answers: per-label agreement "
              f"{out['agreement']:.4f} (need {MIN_AGREE}), positive-label agreement {out['positive_agreement']:.3f}, "
              f"macro-F1 {out.get('macro_f1_new', float('nan')):.1f} vs stored {out.get('macro_f1_stored', float('nan')):.1f}",
              flush=True)
    if reasons:
        sys.exit("[canary] FAILED: " + "; ".join(reasons) + " -> RATE on this setup does not reproduce the stored answers; "
                 "every in-house RATE-87 stage stays blocked")
    print("[canary] passed", flush=True)


def ok(a):
    try:
        r = json.load(open(a.out))
        good = r.get("passed") and r.get("script") == a.script and r.get("script_sha256") == sha256(a.script)
    except (OSError, ValueError):
        good = False
    sys.exit(0 if good else 1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("make")
    for k in ("stem", "arms", "rate-out", "record"):
        p.add_argument(f"--{k}", required=True)
    p = sp.add_parser("check")
    for k in ("record", "script", "out"):
        p.add_argument(f"--{k}", required=True)
    p = sp.add_parser("ok")
    for k in ("out", "script"):
        p.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    {"make": make, "check": check, "ok": ok}[a.cmd](a)


if __name__ == "__main__":
    main()
