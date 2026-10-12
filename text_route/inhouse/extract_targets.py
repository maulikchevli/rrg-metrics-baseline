#!/usr/bin/env python3
"""Dump the German report targets + patient/label frame from the in-house parquet.

Claude's sandbox is deny-read on /workspace/data/inhouse_imaging_data*, so THIS runs as the
user (their venv reads the parquet fine). Emits, per split:
  <out>/targets_<split>.csv   : accnr, befund      (befund = Findings-equivalent target)
  <out>/patients_<split>.csv  : accnr, PatientID, <87 label cols...>   (for the dev split)

befund is the Findings section (report-gen target convention = Findings-only; beurteilung
= impression, NOT a target). Empty/whitespace befund rows are dropped (can't train on them).
"""
from __future__ import annotations
import argparse, os, sys
import pandas as pd

TRAIN_PARQUET = "/workspace/data/inhouse/explore/cohort_train.parquet"
TEST_PARQUET  = "/workspace/data/inhouse/explore/cohort_test.parquet"


def dump(parquet: str, split: str, out: str, target_col: str) -> None:
    df = pd.read_parquet(parquet)
    if "accnr" not in df.columns:
        sys.exit(f"{parquet}: no accnr column")
    if target_col not in df.columns:
        sys.exit(f"{parquet}: no target col {target_col!r}; have e.g. "
                 f"{[c for c in df.columns if c in ('befund','beurteilung','findings_text')]}")
    # targets: accnr, befund (drop empty)
    t = df[["accnr", target_col]].copy()
    t[target_col] = t[target_col].astype(str).str.strip()
    t = t[~t[target_col].str.lower().isin({"", "nan", "none"})]
    t.columns = ["accnr", "befund"]
    t.to_csv(os.path.join(out, f"targets_{split}.csv"), index=False)
    # patients + labels (for stratified patient-grouped dev split)
    label_cols = [c for c in df.columns if "__" in c]  # <organ>__<finding> binary labels
    keep = ["accnr"] + (["PatientID"] if "PatientID" in df.columns else []) + label_cols
    df[keep].to_csv(os.path.join(out, f"patients_{split}.csv"), index=False)
    print(f"[{split}] {len(t)} targets (of {len(df)}), {len(label_cols)} label cols -> {out}",
          file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-parquet", default=TRAIN_PARQUET)
    ap.add_argument("--test-parquet", default=TEST_PARQUET)
    ap.add_argument("--target-col", default="befund")
    ap.add_argument("--out", default=os.path.dirname(os.path.abspath(__file__)) + "/data")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dump(args.train_parquet, "train", args.out, args.target_col)
    dump(args.test_parquet, "test", args.out, args.target_col)
    return 0


if __name__ == "__main__":
    sys.exit(main())
