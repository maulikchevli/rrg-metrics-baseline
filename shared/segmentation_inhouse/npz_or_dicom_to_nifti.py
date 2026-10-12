#!/usr/bin/env python3
"""Materialize {accnr}.nii.gz for the in-house chest-CT cohort — seg pipeline input.

The seg runners (run_vista_seg.py / run_effusion_fast.py / run_nodule_fast.py) are
manifest-driven and require an on-disk .nii.gz per volume. Neither exists yet for this
cohort (inhouse_convert_dicom_to_npz.py writes NPZ, which is the ENCODER cache, not seg input).

Two sources, chosen per-accnr:
  --source npz   (default): reconstruct the image from the pre-converted cache
      /workspace/data/inhouse/preprocessed/{accnr}.npz
      (keys image[X,Y,Z] int16, direction[3,3], spacing[3], origin[3]; LPS).
      This is DRAMATICALLY faster than re-walking DICOM (the dataset docs call DICOM
      IO "brutally slow") and preserves the exact LPS affine — so no RAS mirror.
      Falls back to DICOM automatically if the NPZ is missing.
  --source dicom : read the DICOM series dir (parquet `path`) via SITK ImageSeriesReader
      — the exact logic proven in probe_bench/scripts/inhouse_convert_dicom_to_npz.py:64-69.

Writes LPS-preserving compressed .nii.gz. Skips existing. Atomic write. Skips the
broken-geometry accnrs in --exclude-file. Records HU-warn / error tables.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

DEFAULT_PARQUET = "/workspace/data/inhouse/explore/cohort_test.parquet"
DEFAULT_NPZ_DIR = "/workspace/data/inhouse/preprocessed"
DEFAULT_OUT_DIR = "/workspace/data/inhouse/nifti_test"


def _sitk_from_npz(npz_path: str):
    """Rebuild an SITK image from the cached array + LPS affine (no resample/clip)."""
    import SimpleITK as sitk

    z = np.load(npz_path)
    img_xyz = z["image"].astype(np.int16, copy=False)          # [X,Y,Z]
    arr_zyx = np.ascontiguousarray(img_xyz.transpose(2, 1, 0))  # SITK wants [Z,Y,X]
    out = sitk.GetImageFromArray(arr_zyx)
    out.SetSpacing([float(s) for s in np.asarray(z["spacing"]).ravel()[:3]])
    out.SetDirection([float(d) for d in np.asarray(z["direction"]).astype(float).reshape(-1)[:9]])
    out.SetOrigin([float(o) for o in np.asarray(z["origin"]).ravel()[:3]])
    return out


def _sitk_from_dicom(dicom_dir: str):
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    files = reader.GetGDCMSeriesFileNames(dicom_dir)
    if not files:
        raise RuntimeError("no DICOM files found")
    reader.SetFileNames(files)
    return reader.Execute()  # native LPS affine preserved


def _convert_one(job):
    accnr, npz_path, dicom_dir, out_path, source = job
    out = Path(out_path)
    if out.exists():
        return (accnr, "skip", None)
    try:
        import SimpleITK as sitk

        used = source
        if source == "npz" and not Path(npz_path).is_file():
            used = "dicom"  # graceful fallback
        img = _sitk_from_npz(npz_path) if used == "npz" else _sitk_from_dicom(dicom_dir)

        arr = sitk.GetArrayViewFromImage(img)
        lo, hi = float(arr.min()), float(arr.max())
        hu_warn = lo > -200 or (hi - lo) < 100  # CT sanity (no air / near-constant)

        # SITK picks the writer from the extension, so the temp file MUST end in
        # .nii.gz (a ".partial" suffix -> "Unable to determine ImageIO writer").
        tmp = out.with_name("." + out.name + ".tmp.nii.gz")
        sitk.WriteImage(img, str(tmp), useCompression=True)  # -> gzip .nii.gz
        tmp.replace(out)
        tag = "ok_warn" if hu_warn else "ok"
        return (accnr, tag, f"src={used} min={lo:.1f} max={hi:.1f}" if hu_warn else None)
    except Exception as e:  # noqa: BLE001
        return (accnr, "error", f"{type(e).__name__}: {e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=DEFAULT_PARQUET)
    ap.add_argument("--npz-dir", default=DEFAULT_NPZ_DIR)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--source", choices=("npz", "dicom"), default="npz")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--id-col", default="accnr")
    ap.add_argument("--path-col", default="path")
    ap.add_argument("--exclude-file", default="")   # one accnr per line -> skip
    ap.add_argument("--limit", type=int, default=0, help="convert at most N (0=all; smoke test)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.parquet)
    for c in (args.id_col, args.path_col):
        if c not in df.columns:
            print(f"missing column {c}; have {list(df.columns)[:12]}...", file=sys.stderr)
            return 1

    excl = set()
    if args.exclude_file and Path(args.exclude_file).is_file():
        excl = {l.strip() for l in Path(args.exclude_file).read_text().splitlines() if l.strip()}
        print(f"excluding {len(excl)} broken-geometry accnrs")

    jobs = []
    for _, row in df.iterrows():
        accnr = str(row[args.id_col])
        if accnr in excl:
            continue
        jobs.append((accnr,
                     str(Path(args.npz_dir) / f"{accnr}.npz"),
                     str(row[args.path_col]),
                     str(out_dir / f"{accnr}.nii.gz"),
                     args.source))
        if args.limit and len(jobs) >= args.limit:
            break
    print(f"converting {len(jobs)} series (source={args.source}, {args.workers} workers) -> {out_dir}")

    n_ok = n_skip = n_err = n_warn = 0
    errs, warns = [], []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_convert_one, j) for j in jobs]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="nifti"):
            accnr, st, msg = fut.result()
            if st == "ok":
                n_ok += 1
            elif st == "ok_warn":
                n_ok += 1; n_warn += 1; warns.append(f"{accnr}\t{msg}")
            elif st == "skip":
                n_skip += 1
            else:
                n_err += 1; errs.append(f"{accnr}\t{msg}")
    print(f"\ndone in {(time.time()-t0)/60:.1f} min  ok={n_ok} skip={n_skip} error={n_err} hu_warn={n_warn}")
    if warns:
        (out_dir / "_hu_warnings.tsv").write_text("\n".join(warns) + "\n")
    if errs:
        (out_dir / "_errors.tsv").write_text("\n".join(errs) + "\n")
        print(f"  wrote {len(errs)} errors -> {out_dir/'_errors.tsv'}")
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
