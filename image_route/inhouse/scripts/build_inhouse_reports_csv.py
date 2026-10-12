#!/usr/bin/env python3
"""Build main-format reports CSVs (VolumeName,Findings_EN) from the German targets.

REUSE text_route/inhouse/data/targets_{train,test}.csv (accnr,befund) + dev_ids.csv.
Emits (into --out-dir): inhouse_train_reports.csv (train-minus-dev), inhouse_dev_reports.csv,
inhouse_test_reports.csv. Findings_EN carries the German befund (output is German; the
column name is just the schema, checked at ct_rate.py:189).
"""
from __future__ import annotations
import argparse, csv, os, sys

_EMPTY = {"", "nan", "none", "null"}


def _load(path, kcol):
    with open(path) as f:
        return list(csv.DictReader(f))


def _write(rows, out):
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["VolumeName", "Findings_EN"])
        n = 0
        for acc, txt in rows:
            if (txt or "").strip().lower() in _EMPTY:
                continue
            w.writerow([f"{acc}.nii.gz", txt]); n += 1
    print(f"  wrote {n} rows -> {out}", file=sys.stderr)
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sym-data", default="/workspace/code/text_route/inhouse/data")
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    tr = {r["accnr"]: r["befund"] for r in _load(f"{a.sym_data}/targets_train.csv", "accnr")}
    te = {r["accnr"]: r["befund"] for r in _load(f"{a.sym_data}/targets_test.csv", "accnr")}
    dev = {l.strip() for l in open(f"{a.sym_data}/dev_ids.csv") if l.strip()}

    _write([(a_, t) for a_, t in tr.items() if a_ not in dev], f"{a.out_dir}/inhouse_train_reports.csv")
    _write([(a_, t) for a_, t in tr.items() if a_ in dev], f"{a.out_dir}/inhouse_dev_reports.csv")
    _write(list(te.items()), f"{a.out_dir}/inhouse_test_reports.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
