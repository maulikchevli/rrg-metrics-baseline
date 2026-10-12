#!/usr/bin/env python3
"""Assemble the SYMBOLIC-arm mask tree restricted to Arm-2's EXACT training mask set.

Why: to compare the symbolic (MeasureCT) arm against Arm 2 (CoLiPRI) on identical INPUT
INFORMATION, the symbolic geometry engine must read the SAME masks Arm 2 trained on — no more,
no less. Arm 2 reads, per scan, from /workspace/data/ct_rate/masks/ct_rate_{val,train}/<stem>/
(see arm3/regions.py):
  - VISTA organ masks (aorta, heart, lung lobes, liver, kidneys, vessels, ... = CANONICAL_REGIONS)
  - TotalSegmentator effusions: pleural_effusion.nii.gz, pericardial_effusion.nii.gz
  - LUNA16 nodules: luna_nodules.nii.gz (+ luna_detections.json, long_axis_mm)
It does NOT use VoxTell (voxtell_*) or DLCS (dlcs_*). This script builds a FILTERED tree
(symlinks, ~free) containing exactly that set, and renames the LUNA nodule mask to the filename
the MeasureCT geometry engine reads for the nodule lane (lung_nodules.nii.gz).

Output:
  <out_root>/ct_rate_<split>/<stem>/*.nii.gz            (symlinks into the Arm-2 tree)
  <out_root>/manifest_<split>.csv                       (VolumeName,nifti_path,mask_dir) for record.py

SMOKE FIRST: run with --limit 1, then point record.py at manifest_val.csv for that one scan and
confirm (a) the nodule measurement is populated from LUNA and (b) aorta/effusion rows appear,
BEFORE building all 1564. See text_route/vista_worksheets/RUNBOOK.md stage 0.
"""
from __future__ import annotations
import argparse, csv, os, sys
from pathlib import Path

ARM2_ROOT = "/workspace/data/ct_rate/masks"          # Arm-2 / regions.py source tree
VAL_MANIFEST = "/workspace/code/shared/segmentation_toolbox/data/ts_manifest_full.csv"

# Files to EXCLUDE from the symbolic mask_dir (everything else — the VISTA organs + TS effusions —
# is symlinked through unchanged). We drop VoxTell + DLCS + the TS screening-nodule mask, because
# Arm 2 was NOT trained on them.
EXCLUDE_EXACT = {
    "dlcs_nodules.nii.gz", "nodule_detections.json",   # DLCS (train-only; not used)
    "lung_nodules.nii.gz",                              # TS screening nodule -> replaced by LUNA below
    "lung.nii.gz", "lung_pleural.nii.gz",              # whole-lung helpers not measured
}
EXCLUDE_PREFIX = ("voxtell_",)                          # all VoxTell lesion lanes


def derive_nifti_path(stem: str, split: str) -> str:
    """valid_1000_a_1 -> /workspace/data/ct_rate/validation/valid_1000/valid_1000_a/valid_1000_a_1.nii.gz"""
    parts = stem.split("_")                             # [valid,1000,a,1]
    sub = "validation" if split == "val" else "train"
    patient = "_".join(parts[:2])                       # valid_1000
    scan = "_".join(parts[:3])                          # valid_1000_a
    return f"/workspace/data/ct_rate/{sub}/{patient}/{scan}/{stem}.nii.gz"


def load_nifti_map(manifest: str | None) -> dict[str, str]:
    m: dict[str, str] = {}
    if manifest and os.path.isfile(manifest):
        with open(manifest, newline="") as f:
            for row in csv.DictReader(f):
                stem = row["VolumeName"].replace(".nii.gz", "")
                m[stem] = row["nifti_path"]
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["val", "train"], required=True)
    ap.add_argument("--out-root", required=True, help="dest tree root, e.g. .../masks_symbolic_vista")
    ap.add_argument("--arm2-root", default=ARM2_ROOT)
    ap.add_argument("--manifest", default=None, help="source manifest for nifti_path (default: ts_manifest_full for val, else derived)")
    ap.add_argument("--limit", type=int, default=0, help="smoke: only first N scans")
    args = ap.parse_args()

    src_root = Path(args.arm2_root) / f"ct_rate_{args.split}"
    if not src_root.is_dir():
        print(f"FATAL: source tree not found: {src_root}", file=sys.stderr); return 2
    out_root = Path(args.out_root)
    dst_split = out_root / f"ct_rate_{args.split}"
    dst_split.mkdir(parents=True, exist_ok=True)

    manifest = args.manifest or (VAL_MANIFEST if args.split == "val" else None)
    nifti_map = load_nifti_map(manifest)

    stems = sorted(p.name for p in src_root.iterdir() if p.is_dir())
    if args.limit:
        stems = stems[: args.limit]
    print(f"[masks] split={args.split}  scans={len(stems)}  src={src_root}  dst={dst_split}")

    rows, n_nodule, n_eff, n_skip = [], 0, 0, 0
    for stem in stems:
        s_dir, d_dir = src_root / stem, dst_split / stem
        d_dir.mkdir(parents=True, exist_ok=True)
        files = {p.name for p in s_dir.iterdir()}
        # 1) pass-through the allowed organ + effusion masks
        for name in files:
            if name in EXCLUDE_EXACT or name.startswith(EXCLUDE_PREFIX):
                continue
            if name in ("luna_nodules.nii.gz", "luna_detections.json"):
                continue                                # handled below
            link = d_dir / name
            if not link.exists():
                link.symlink_to(s_dir / name)
        if (s_dir / "pleural_effusion.nii.gz") in {s_dir / f for f in files}:
            n_eff += 1
        # 2) LUNA nodule -> the geometry's nodule-lane filename (lung_nodules.nii.gz)
        luna = s_dir / "luna_nodules.nii.gz"
        if luna.exists():
            tgt = d_dir / "lung_nodules.nii.gz"
            if not tgt.exists():
                tgt.symlink_to(luna)
            det = s_dir / "luna_detections.json"
            if det.exists() and not (d_dir / "luna_detections.json").exists():
                (d_dir / "luna_detections.json").symlink_to(det)
            n_nodule += 1

        nifti = nifti_map.get(stem) or derive_nifti_path(stem, args.split)
        if not os.path.isfile(nifti):
            n_skip += 1
        rows.append({"VolumeName": f"{stem}.nii.gz", "nifti_path": nifti, "mask_dir": str(d_dir)})

    man_out = out_root / f"manifest_{args.split}.csv"
    with open(man_out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["VolumeName", "nifti_path", "mask_dir"])
        w.writeheader(); w.writerows(rows)
    print(f"[masks] wrote {len(rows)} rows -> {man_out}")
    print(f"[masks] scans with LUNA nodule mask: {n_nodule}/{len(stems)} ; with effusion: {n_eff}/{len(stems)}")
    if n_skip:
        print(f"[masks] WARN: {n_skip} nifti_path(s) not found on disk — check derive/manifest", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
