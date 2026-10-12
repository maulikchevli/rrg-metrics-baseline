#!/usr/bin/env python3
"""Full measurement panel for the German cohort: recall + PRECISION + HALLUCINATION
+ true FABRICATION.

Measurements have TWO independent references and they answer different questions, so
we keep them separate (an earlier version fused them and produced a misleading 0%
hallucination for mask-grounded arms):

  A) reference REPORT (the radiologist's befund; RadGenome-style, = the paper's GT)
     - report Prec / Rec / F1   : did the model state the numbers the radiologist wrote
     - HALLUC% = 100 - Prec     : emitted numbers NOT in the report
     tolerance = TIGHT (same-number): |p-r| <= max(1mm, 10%)

  B) segmentation MASK-GT (records size_mm; objective measured sizes)
     - mask Rec / w2mm / MAE    : did the model reproduce the objectively-measured sizes
     tolerance = LOOSE (same-finding): |p-g| <= max(4mm, 25%)   [as in score_paper_row.py]

  FABRIC% = emitted numbers matching NEITHER the report NOR the mask (tight tol) = truly
  invented, with no basis in either source. This is the real hallucination signal and it
  separates over-reporting (symbolic template: FABRIC 0) from decoding-fabrication
  (image tokens: FABRIC ~30-40%). NOTE: report-HALLUC lumps over-reporting + fabrication;
  FABRIC isolates the invented part.

  python score_measurements_full.py            # all arms
  python score_measurements_full.py global_ft  # subset
"""
from __future__ import annotations
import csv, json, os, sys

ROOT = "/workspace/code/shared/segmentation_inhouse"
RECORDS = f"{ROOT}/symbolic/data/records_inhouse_test"
TARGETS = f"{ROOT}/symbolic/data/targets_test.csv"
BASE_DIR, SYM = f"{ROOT}/inhouse_image/out", f"{ROOT}/symbolic/data"
import re
NUM = re.compile(r'(\d+(?:[.,]\d+)?)\s*(mm|cm)', re.I)

ARMS = [
    ("nvreason_ct", "text", "/workspace/code/evaluation/inhouse_rate/arms/nvreason_ct.csv"),
    ("symbolic_raw",         "dir", f"{SYM}/reports_raw"),
    ("symbolic_ctrate_noft", "dir", f"{SYM}/reports_ctrate_noft"),
    ("symbolic_ctrate_noft_fixed", "dir", f"{SYM}/reports_ctrate_noft_fixed"),
    ("symbolic_ctrate_noft_full", "dir", f"{SYM}/reports_ctrate_noft_full"),
    ("symbolic_prompt", "dir",   f"{SYM}/reports_de_prompt"),
    ("symbolic_prompt_fixed",   "dir", f"{SYM}/reports_de_prompt_fixed"),    # classifier-fix, greedy (collapsed)
    ("symbolic_prompt_fixed_s", "dir", f"{SYM}/reports_de_prompt_fixed_s"),  # classifier-fix, sampled
    ("symbolic_lora",   "dir",   f"{SYM}/reports_de_lora"),
    ("symbolic_lora_fixed", "dir", f"{SYM}/reports_de_lora_fixed"),
    ("symbolic_prompt_fixed_s_ck", "dir", f"{SYM}/reports_de_prompt_fixed_s_ck"),
    ("global_noft",     "jsonl", f"{BASE_DIR}/global_noft.jsonl"),
    ("global_ft",       "jsonl", f"{BASE_DIR}/global_ft.jsonl"),
    ("lesion_noft",     "jsonl", f"{BASE_DIR}/lesion_noft.jsonl"),
    ("lesion_ft",       "jsonl", f"{BASE_DIR}/lesion_ft.jsonl"),
    ("anat_noft",       "jsonl", f"{BASE_DIR}/anat_noft.jsonl"),
    ("anat_ft",         "jsonl", f"{BASE_DIR}/anat_ft.jsonl"),
    ("hybrid_noft",     "jsonl", f"{BASE_DIR}/hybrid_noft.jsonl"),
]

FIND = lambda x: max(4.0, 0.25 * x)   # same-finding window (mask recall)
NUMT = lambda x: max(1.0, 0.10 * x)   # same-number window (report precision / fabrication)


def nums_mm(t):
    return [float(v.replace(",", ".")) * (10 if u.lower() == "cm" else 1)
            for v, u in NUM.findall(t or "")]


def gt_mm(acc):
    p = os.path.join(RECORDS, acc + ".json")
    if not os.path.isfile(p):
        return None
    return [float(it["size_mm"]) for it in json.load(open(p)).get("items", [])
            if it.get("size_mm") not in (None, 0)]


def hit(p, refs, tolf):
    return any(abs(p - r) <= tolf(r) for r in refs)


def one_to_one(preds, refs, tolf):
    pairs = sorted((abs(p - r), i, j) for i, p in enumerate(preds) for j, r in enumerate(refs)
                   if abs(p - r) <= tolf(r))
    up, ur, m = set(), set(), 0
    for _, i, j in pairs:
        if i not in up and j not in ur:
            up.add(i); ur.add(j); m += 1
    return m


def arm_rows(kind, src, reports):
    if kind == "jsonl":
        for line in open(src):
            if line.strip():
                d = json.loads(line)
                acc = d["volume_name"].replace(".nii.gz", "")
                yield acc, d.get("prediction", ""), reports.get(acc, "")
    else:
        for fn in sorted(os.listdir(src)):
            if fn.endswith(".json"):
                acc = fn[:-5]
                yield acc, json.load(open(os.path.join(src, fn))).get("report", ""), reports.get(acc, "")


def score(kind, src, reports):
    gt_tot = matched = emit = w2 = 0          # mask-GT recall
    abserr = []
    rep_m = rep_pred = rep_gt = fab = 0       # report P/R + fabrication
    n = 0
    for acc, pred, rep in arm_rows(kind, src, reports):
        n += 1
        ps = nums_mm(pred); gts = gt_mm(acc); rns = nums_mm(rep)
        emit += len(ps)
        # A) mask-GT recall (same-finding window)
        if gts is not None:
            used = [False] * len(ps); gt_tot += len(gts)
            for gg in gts:
                best, bd = -1, 1e9
                for j, p in enumerate(ps):
                    d = abs(p - gg)
                    if d <= FIND(gg) and d < bd:
                        bd, best = d, j
                if best >= 0:
                    matched += 1; used[best] = True; abserr.append(bd); w2 += (bd <= 2.0)
        # B) report P/R (same-number window) + fabrication (neither report nor mask)
        rep_pred += len(ps)                      # precision denominator = ALL emitted numbers
        if rns:
            rep_m += one_to_one(ps, rns, NUMT); rep_gt += len(rns)
        for p in ps:
            if not hit(p, rns, NUMT) and not hit(p, gts or [], NUMT):
                fab += 1
    P = 100 * rep_m / rep_pred if rep_pred else 0
    R = 100 * rep_m / rep_gt if rep_gt else 0
    return dict(
        n=n, emit=emit,
        mask_rec=100 * matched / gt_tot if gt_tot else 0,
        w2mm=100 * w2 / matched if matched else 0,
        mae=sum(abserr) / len(abserr) if abserr else 0,
        Prep=P, Rrep=R, F1rep=2 * P * R / (P + R) if (P + R) else 0,
        halluc=100 - P, fabric=100 * fab / emit if emit else 0,
    )


def main():
    only = set(sys.argv[1:])
    reports = {r["accnr"]: r["befund"] for r in csv.DictReader(open(TARGETS))}
    print(f"{'arm':16s} {'n':>4} {'emit':>6} | {'mRec%':>5} {'w2mm':>5} {'MAE':>5} | "
          f"{'Prec%':>5} {'Rec%':>5} {'F1%':>5} {'HALL%':>5} {'FAB%':>5}")
    print(f"{'':16s} {'':>4} {'':>6} | {'-- vs MASK-GT --':^17s} | "
          f"{'--------- vs REPORT (tight) ---------':^35s}")
    for arm, kind, src in ARMS:
        if only and arm not in only:
            continue
        if not os.path.exists(src) or (kind == "jsonl" and os.path.getsize(src) == 0):
            print(f"{arm:16s}  (absent — not generated yet)"); continue
        m = score(kind, src, reports)
        print(f"{arm:16s} {m['n']:>4} {m['emit']:>6} | {m['mask_rec']:>4.1f}% {m['w2mm']:>4.0f}% "
              f"{m['mae']:>5.2f} | {m['Prep']:>4.1f}% {m['Rrep']:>4.1f}% {m['F1rep']:>4.1f}% "
              f"{m['halluc']:>4.1f}% {m['fabric']:>4.1f}%")


if __name__ == "__main__":
    main()
