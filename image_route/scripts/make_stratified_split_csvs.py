"""Materialize per-split reports CSVs from the original stratified partition manifest.

Reads:
  - /workspace/data/ct_rate/reports/ctrate_train_dev_stratified_seed0.csv
       (VolumeName, patient, split ∈ {train, dev}; 24,127 rows, all from CT-RATE train)
  - /workspace/data/ct_rate/reports/train_reports.csv
       (VolumeName + Findings_EN + all the other CT-RATE columns)

Writes:
  - /workspace/data/ct_rate/reports/train_stratified_seed0_reports.csv (~22,955)
  - /workspace/data/ct_rate/reports/dev_stratified_seed0_reports.csv   (~1,172)

Column layout matches the source `train_reports.csv` so existing code (CTRateDataset
+ ReportCollator + eval_stage3_with_wandb.sh) reads it without changes. The
`split` column from the stratified manifest is DROPPED after filtering (each
derived CSV represents exactly one split).

The original `/workspace/data/ct_rate/reports/validation_reports.csv` (1,564 rows) is
untouched -- it stays as the held-out final test set, only used by the
post-training eval pass.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REPORTS_DIR = Path("/workspace/data/ct_rate/reports")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stratified-csv",
                    default=REPORTS_DIR / "ctrate_train_dev_stratified_seed0.csv")
    ap.add_argument("--reports-csv",
                    default=REPORTS_DIR / "train_reports.csv")
    ap.add_argument("--out-dir", default=REPORTS_DIR)
    args = ap.parse_args()

    strat = pd.read_csv(args.stratified_csv)
    reports = pd.read_csv(args.reports_csv)
    print(f"[stratify] stratified manifest: {len(strat):,} rows "
          f"({strat['split'].value_counts().to_dict()})")
    print(f"[stratify] reports CSV        : {len(reports):,} rows "
          f"({reports.shape[1]} columns)")

    # Merge on VolumeName (inner: drops any manifest rows whose report row is
    # missing, and any report rows not in the manifest). Prints coverage.
    merged = reports.merge(strat[["VolumeName", "split"]],
                           on="VolumeName", how="inner")
    print(f"[stratify] merged inner join  : {len(merged):,} rows")
    dropped_manifest = len(strat) - len(merged)
    dropped_reports = len(reports) - len(merged)
    if dropped_manifest:
        print(f"[stratify]   {dropped_manifest} manifest rows had no matching report")
    if dropped_reports:
        print(f"[stratify]   {dropped_reports} report rows were not in the manifest "
              f"(expected: CT-RATE val is in reports but not in the stratified manifest)")

    out_dir = Path(args.out_dir)
    for split_name in ("train", "dev"):
        subset = merged[merged["split"] == split_name].drop(columns=["split"])
        out = out_dir / f"{split_name}_stratified_seed0_reports.csv"
        subset.to_csv(out, index=False)
        print(f"[stratify] wrote {out} : {len(subset):,} rows")


if __name__ == "__main__":
    main()
