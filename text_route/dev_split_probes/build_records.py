#!/usr/bin/env python3
"""Rebuild the classifier block of stored worksheets from a dev-fitted probe. Geometry items are copied unchanged.

Two outputs, the same two steps as the stored CT-RATE recipe:
  base  = record.py's classifier block: findings_classifier = the 18 probe probabilities (rounded to 3), and for every
          non-measurable label a section {prob, reportable, reason} from reportability.is_reportable_section (unchanged
          code). Ext sections are kept as they are. (Input of the template; the template re-thresholds itself.)
  fixed = value_dump/build_fixed_records.py run unchanged on `base`, except that its THR literal is replaced by the
          dev thresholds (same keys). (Input of the prompted and LoRA writers.)

    --mode ctrate : src = runs/symbolic_ofix/ctrate/records_val (18-label block replaced)
    --mode inhouse: src = runs/symbolic_zfix/inhouse/records_test_fixed (the 87-label block and its sections are removed
                    and the CT-RATE 18-label block is put in: the "as trained on CT-RATE" setting)

    <eval py> build_records.py --mode ctrate|inhouse --src DIR --probe probe.npz --thr thresholds.json --base OUT1 --fixed OUT2
Regression (stored probe + stored THR): --thr stored reproduces records_val / records_val_fixed.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

RW = Path("/workspace/code/text_route/report_writer")
sys.path.insert(0, str(RW)); sys.path.insert(0, str(RW.parent / "measurement_benchmark"))
import reportability as R  # noqa: E402

BFR = Path("/workspace/code/scripts/symbolic_vista/value_dump/build_fixed_records.py")
HERE = Path(__file__).resolve().parent


def patched_bfr(thr: dict | None) -> Path:
    s = BFR.read_text()
    start = s.index("THR = {"); end = s.index("}", start) + 1
    if s.count("THR = {") != 1:
        raise SystemExit("build_fixed_records.py changed")
    old = eval(s[start:end].split("=", 1)[1])                       # the stored literal (dict of floats)
    if thr is not None:
        new = {k: float(thr[k]) for k in old}                       # same keys, same order
        s = s[:start] + "THR = " + repr(new) + s[end:]
    p = HERE / ("_build_fixed_records_stored.py" if thr is None else "_build_fixed_records_devprobe.py")
    p.write_text(s)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ctrate", "inhouse"), required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--probe", required=True, help="npz: ids, probs, labels (record.load_colipri format)")
    ap.add_argument("--thr", required=True, help="thresholds.json, or 'stored' (regression)")
    ap.add_argument("--base", required=True)
    ap.add_argument("--fixed", required=True)
    a = ap.parse_args()
    z = np.load(a.probe, allow_pickle=True)
    labels = [str(x) for x in z["labels"]]
    probs = {str(v): z["probs"][i] for i, v in enumerate(z["ids"])}
    os.makedirs(a.base, exist_ok=True)
    n = miss = 0
    for p in sorted(glob.glob(os.path.join(a.src, "*.json"))):
        rec = json.load(open(p))
        if not isinstance(rec, dict) or "findings_classifier" not in rec:
            continue
        vid = rec["VolumeName"]
        key = vid if vid in probs else (vid.replace(".nii.gz", "") if vid.replace(".nii.gz", "") in probs else None)
        if key is None:
            miss += 1; continue
        col = {labels[j]: float(probs[key][j]) for j in range(len(labels))}
        new = copy.deepcopy(rec)
        old_sec = rec.get("sections_present", {})
        if a.mode == "inhouse":                       # drop the 87-label block and its sections; keep ext sections
            old_sec = {k: v for k, v in old_sec.items() if v.get("ext")}
        sec = {}
        base_new = {}
        for label, prob in col.items():
            if label in R.MEASURABLE_LABELS:
                continue
            ok, why = R.is_reportable_section(label, prob)
            base_new[label] = {"prob": round(prob, 3), "reportable": ok, "reason": why}
        # key order as record.py writes it: the 18-label sections first, then the ext sections
        for k, v in base_new.items():
            sec[k] = v
        for k, v in old_sec.items():
            if k not in base_new and k not in rec.get("findings_classifier", {}) or v.get("ext"):
                sec.setdefault(k, v)
        new["findings_classifier"] = {k: round(v, 3) for k, v in col.items()}
        new["sections_present"] = sec
        new["n_reportable_sections"] = sum(bool(s.get("reportable")) for s in sec.values())
        json.dump(new, open(os.path.join(a.base, os.path.basename(p)), "w"))
        n += 1
    if miss:
        raise SystemExit(f"{miss} records without probe probabilities")
    thr = None if a.thr == "stored" else json.load(open(a.thr))
    script = patched_bfr(thr)
    r = subprocess.run([sys.executable, str(script), a.base, a.fixed], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stdout + r.stderr)
    print(f"base {n} -> {a.base}; fixed -> {a.fixed}\n{r.stdout.splitlines()[0] if r.stdout else ''}", flush=True)


if __name__ == "__main__":
    main()
