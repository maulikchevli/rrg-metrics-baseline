"""Post-extraction helper: create a dev-subset view of the anatomical cache.

The extraction script writes one .pt per CT-RATE-train scan into
`{ROOT}/anatomical/train/`. Under the stratified split, ~1,172 of those scans
belong to the "dev" subset used for training-time evaluation. This script
creates `{ROOT}/anatomical/dev/` containing SYMLINKS to just the dev-subset
files, so the training config can point `embeddings_dir_val` at a directory
that ONLY contains dev-subset .pt files.

Rationale:
  - CTRateDataset filters by "does this VolumeName's .pt exist in embeddings_dir";
    with the dev-subset symlink dir, that filter cleanly yields the dev subset
    without any CSV/dir crossover confusion.
  - Symlinks so no disk duplication (~1172 * 75 KB ≈ 88 MB spared).

Run once, after `scripts/extract_anatomical_pooled_embeddings.py --split train`
completes.

Usage:
    python image_route/scripts/link_anatomical_dev_cache.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-csv",
                    default=Path("/workspace/data/ct_rate/reports/dev_stratified_seed0_reports.csv"))
    ap.add_argument("--src-dir",
                    default=Path("/workspace/data/ct_rate_embeddings/anatomical/train"))
    ap.add_argument("--dst-dir",
                    default=Path("/workspace/data/ct_rate_embeddings/anatomical/dev"))
    ap.add_argument("--force", action="store_true",
                    help="Remove and rebuild the dst dir if it exists.")
    args = ap.parse_args()

    src, dst = Path(args.src_dir), Path(args.dst_dir)
    if not src.is_dir():
        sys.exit(f"[error] src dir not found: {src}")

    df = pd.read_csv(args.dev_csv)
    print(f"[symlink] dev subset from {args.dev_csv}: {len(df):,} rows")

    if dst.exists():
        if args.force:
            for p in dst.iterdir():
                if p.is_symlink() or p.is_file():
                    p.unlink()
        elif any(dst.iterdir()):
            sys.exit(f"[error] {dst} exists and is non-empty; pass --force to rebuild")
    dst.mkdir(parents=True, exist_ok=True)

    n_ok = n_missing = 0
    for vn in df["VolumeName"]:
        stem = vn.replace(".nii.gz", ".pt")
        src_p = src / stem
        dst_p = dst / stem
        if not src_p.exists():
            n_missing += 1
            continue
        if dst_p.exists() or dst_p.is_symlink():
            dst_p.unlink()
        dst_p.symlink_to(src_p)
        n_ok += 1

    print(f"[symlink] created {n_ok:,} symlinks in {dst}")
    if n_missing:
        print(f"[symlink] {n_missing} dev scans had no cache file "
              f"(likely no whole-scan COLIPRI embedding on disk -- normal attrition)")


if __name__ == "__main__":
    main()
