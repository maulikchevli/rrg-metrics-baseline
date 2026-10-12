#!/usr/bin/env python3
"""Split each accnr's VISTA multilabel -> per-organ masks INTO its mask_dir (skip-existing).

Geometry reads per-organ files <mask_dir>/<roi>.nii.gz; in-house VISTA is one multilabel per
accnr on /workspace/data/cache. This joins the split organ files next to the effusion/nodule files
already in each mask_dir. Runs as the user (mask dirs are write-protected to Claude).
"""
from __future__ import annotations
import argparse, csv, os, sys
from concurrent.futures import ProcessPoolExecutor, as_completed

MB = "/workspace/code/shared/segmentation_toolbox"
sys.path.insert(0, MB)
from vista_adapter import split_vista_multilabel, TS_TO_VISTA  # noqa: E402


def _read_manifest(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def _one(args):
    acc, mask_dir, ml_root = args
    ml = os.path.join(ml_root, acc, f"{acc}_trans.nii.gz")
    if not os.path.isfile(ml):
        return (acc, "no-multilabel")
    if os.path.isfile(os.path.join(mask_dir, "aorta.nii.gz")):
        return (acc, "skip")
    if not os.path.isdir(mask_dir):
        return (acc, "no-mask-dir")
    try:
        split_vista_multilabel(ml, mask_dir, mapping=TS_TO_VISTA)
        return (acc, "ok")
    except Exception as e:  # noqa: BLE001
        return (acc, f"err:{type(e).__name__}:{e}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ml-root", required=True, help="/workspace/data/cache/vista_multilabels/inhouse_{train,test}")
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    jobs = []
    for r in _read_manifest(a.manifest):
        acc = r["VolumeName"][:-7] if r["VolumeName"].endswith(".nii.gz") else r["VolumeName"]
        jobs.append((acc, r["mask_dir"], a.ml_root))
    print(f"[vista-split] {len(jobs)} accnrs, {a.workers} workers", flush=True)
    n = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(_one, j) for j in jobs]):
            acc, st = fut.result()
            k = st.split(":")[0]
            n[k] = n.get(k, 0) + 1
    print(f"[vista-split] {n}", flush=True)
    return 0 if n.get("err", 0) == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
