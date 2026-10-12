#!/usr/bin/env python3
"""Build inhouse_seg_manifest.csv for the in-house chest-CT cohort.

Emits the exact header the CT-RATE seg runners consume
(build_full_train_seg_manifest.py:11-12):

    VolumeName,nifti_path,mask_dir,has_aorta_gt,has_effusion_gt

  VolumeName    = <accnr>.nii.gz  (VISTA strips a trailing .nii.gz for its stem)
  nifti_path    = <nifti_dir>/<accnr>.nii.gz
  mask_dir      = <mask_root>/<accnr>            (VISTA split + effusion + nodule write here)
  has_aorta_gt  = 0                              (only gates optional GT comparison, not seg)
  has_effusion_gt = 1 iff --effusion-col is set and truthy for the row, else 0

Only rows whose NIfTI actually exists on disk are emitted (so broken-geometry /
failed conversions are skipped and the seg run never trips on a missing file).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import pandas as pd

DEFAULT_PARQUET = "/workspace/data/inhouse/explore/cohort_test.parquet"
DEFAULT_NIFTI = "/workspace/data/inhouse/nifti_test"
DEFAULT_MASKROOT = "/workspace/data/inhouse/lung_masks"
DEFAULT_OUT = ("/workspace/code/text_route/report_writer/"
               "data/cohorts/inhouse_seg_manifest.csv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--nifti-dir", default=DEFAULT_NIFTI)
    ap.add_argument("--mask-root", default=DEFAULT_MASKROOT)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--id-col", default="accnr")
    ap.add_argument("--effusion-col", default="",
                    help="parquet column for pleural-effusion GT (optional; default all 0)")
    args = ap.parse_args()

    df = pd.read_parquet(args.parquet)
    if args.id_col not in df.columns:
        print(f"missing id col {args.id_col}; have {list(df.columns)[:12]}...", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    n = miss = 0
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["VolumeName", "nifti_path", "mask_dir", "has_aorta_gt", "has_effusion_gt"])
        for _, row in df.iterrows():
            accnr = str(row[args.id_col])
            nifti = os.path.join(args.nifti_dir, f"{accnr}.nii.gz")
            if not os.path.isfile(nifti):
                miss += 1
                continue
            eff = 0
            if args.effusion_col and args.effusion_col in df.columns:
                try:
                    eff = int(float(row[args.effusion_col]) >= 0.5)
                except (TypeError, ValueError):
                    eff = int(bool(row[args.effusion_col]))
            w.writerow([f"{accnr}.nii.gz", nifti, os.path.join(args.mask_root, accnr), 0, eff])
            n += 1
    print(f"wrote {n} rows -> {args.out}  (skipped {miss} without on-disk NIfTI)", file=sys.stderr)
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main())
