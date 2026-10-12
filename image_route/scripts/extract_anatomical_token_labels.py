"""Sidecar CPU extractor: persist per-scan (K, 13824) fractional weights.

For MedARC-style within-anatomy pooling we need to know, at training time,
WHICH cached patch tokens belong to WHICH anatomy. The existing extractor
(scripts/extract_anatomical_pooled_embeddings.py) computes this mapping
inline as `mask_to_patch_weights(...)` and immediately collapses it into a
(K, 768) pooled vector, then discards the weights.

This script rebuilds the same weights and PERSISTS them so downstream pool
functions in vlm_rrg/models/vlm_3d/medarc_pool.py can operate on token-level
membership. No COLIPRI re-run: the (13824, 768) token cache from
/workspace/data/ct_rate_embeddings/{split}/ is reused as-is, and VISTA-3D
masks are the same ones the existing extractor consumes.

Output layout:
    {out_root}/{split}/{stem}.pt   with keys
        weights:        (K, 13824) fp16    -- per-slot fractional occupancy
        format_version: "anatomical_weights_v1"
        num_slots:      K
        labels_yaml:    str                -- source-of-truth path (audit trail)

Runtime:
    CPU-only. On 32 workers: train (~22k) in ~15-30 min, val (~1.5k) in ~1-2 min.
    Disk: (K=63, N=13824) fp16 = ~1.7 MB / scan; ~46 GB for CT-RATE train.

Sandbox note:
    /workspace/data/ct_rate_embeddings/ is not writable from Claude's sandbox.
    Run from a normal shell.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torchio as tio

from medregion_preprocess.anatomical_pool import (
    MASK_ROOTS,
    N_PATCHES,
    build_mask_transform,
    load_slot_table,
    mask_to_patch_weights,
)
from medregion_preprocess.vista3d import resolve_mask_path
from vlm_rrg.data.ct_rate import resolve_volume_path


AFFINE_MISMATCH_TOL: float = 1e-4       # matches roi_bbox.py / extract_anatomical_pooled_embeddings.py

_WORKER_CTX: dict = {}


def _init_worker(labels_yaml: str, mask_root: str, embed_root: str,
                 ct_root: str, out_dir: str, strict_affine: bool) -> None:
    """mp.Pool initializer -- one-shot per-process cache of transforms + slot table."""
    names, ids = load_slot_table(Path(labels_yaml))
    _WORKER_CTX["names"] = names
    _WORKER_CTX["ids"] = ids
    _WORKER_CTX["transform"] = build_mask_transform()
    _WORKER_CTX["mask_root"] = Path(mask_root)
    _WORKER_CTX["embed_root"] = Path(embed_root)
    _WORKER_CTX["ct_root"] = Path(ct_root)
    _WORKER_CTX["out_dir"] = Path(out_dir)
    _WORKER_CTX["strict_affine"] = strict_affine
    _WORKER_CTX["labels_yaml"] = labels_yaml


def _process_one(volume_name: str) -> dict:
    stem = volume_name.replace(".nii.gz", "")
    out_p = _WORKER_CTX["out_dir"] / f"{stem}.pt"

    if out_p.exists():
        return {"stem": stem, "status": "skipped_exists"}

    try:
        # ---- 1) confirm the whole-scan token cache exists (we don't LOAD it,
        # we just want to make sure the (weights, tokens) pair will be usable).
        # Loading (13824, 768) bf16 per scan just to shape-check is 21 MB of
        # I/O that we then throw away -- skip.
        embed_p = _WORKER_CTX["embed_root"] / f"{stem}.pt"
        if not embed_p.exists():
            return {"stem": stem, "status": "no_embed", "path": str(embed_p)}

        # ---- 2) load VISTA-3D mask (+ affine parity check when strict)
        mask_p = resolve_mask_path(_WORKER_CTX["mask_root"], stem)
        if not mask_p.exists():
            return {"stem": stem, "status": "no_mask", "path": str(mask_p)}
        mask_im = nib.load(str(mask_p))
        mask_arr = np.asarray(mask_im.dataobj, dtype=np.uint8)
        mask_affine = mask_im.affine

        if _WORKER_CTX["strict_affine"]:
            ct_p = resolve_volume_path(_WORKER_CTX["ct_root"], volume_name)
            if not ct_p.exists():
                return {"stem": stem, "status": "no_ct", "path": str(ct_p)}
            rimg = nib.load(str(ct_p))
            diff = float(np.max(np.abs(rimg.affine - mask_affine)))
            if diff > AFFINE_MISMATCH_TOL or tuple(rimg.shape) != mask_arr.shape:
                return {"stem": stem, "status": "affine_mismatch",
                        "affine_diff": diff,
                        "ct_shape": list(rimg.shape),
                        "mask_shape": list(mask_arr.shape)}

        # ---- 3) label-safe resample to 192^3 (nearest neighbor via LabelMap)
        label_map = tio.LabelMap(tensor=mask_arr[None, ...], affine=mask_affine)
        transformed = _WORKER_CTX["transform"](label_map)
        mask_192 = transformed.data[0].numpy().astype(np.uint8)

        # ---- 4) mask -> (K, 13824) fractional weights (float32 internal)
        weights = mask_to_patch_weights(mask_192, _WORKER_CTX["ids"])
        assert weights.shape[1] == N_PATCHES, \
            f"weights width {weights.shape[1]} != N_PATCHES {N_PATCHES}"

        # Cast to fp16 for storage (~half disk; math is done in fp32 at load time).
        weights_fp16 = torch.from_numpy(weights).to(torch.float16)

        # ---- 5) save
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": weights_fp16,
            "format_version": "anatomical_weights_v1",
            "num_slots": len(_WORKER_CTX["names"]),
            "labels_yaml": _WORKER_CTX["labels_yaml"],
        }
        tmp_p = out_p.with_suffix(".pt.tmp")
        torch.save(payload, tmp_p)
        tmp_p.rename(out_p)

        # Coverage stat = fraction of patches with any non-background weight.
        covered = int((weights.sum(axis=0) > 0).sum())
        return {"stem": stem, "status": "ok",
                "K": weights.shape[0], "covered_patches": covered}
    except Exception as e:  # noqa: BLE001
        return {"stem": stem, "status": "error",
                "error": f"{type(e).__name__}: {e}"}


def build_stem_list(reports_csv: Path, max_samples: int | None) -> list[str]:
    """Same dedup-by-(patient, study) rule as CTRateDataset / the pool extractor."""
    import pandas as pd
    df = pd.read_csv(reports_csv)
    df = df.dropna(subset=["Findings_EN"])
    stems: list[str] = []
    seen: set[tuple[str, str]] = set()
    for vn in df["VolumeName"].tolist():
        parts = vn.replace(".nii.gz", "").split("_")
        if len(parts) < 4:
            continue
        key = (parts[0] + "_" + parts[1], parts[2])
        if key in seen:
            continue
        seen.add(key)
        stems.append(vn)
    if max_samples:
        stems = stems[:max_samples]
    return stems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "validation"], required=True)
    ap.add_argument("--labels-yaml", type=Path,
                    default=Path("image_route/configs/anatomical_labels_v2.yaml"))
    ap.add_argument("--embed-root", type=Path,
                    default=Path("/workspace/data/ct_rate_embeddings"),
                    help="Root of the whole-scan (13824, 768) token cache.")
    ap.add_argument("--ct-root", type=Path, default=Path("/workspace/data/ct_rate"))
    ap.add_argument("--reports-csv", type=Path, default=None,
                    help="if unset, uses <ct-root>/reports/{split}_reports.csv")
    ap.add_argument("--out-root", type=Path,
                    default=Path("/workspace/data/ct_rate_embeddings/anatomical_weights"))
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--manifest", type=Path, default=None,
                    help="JSONL manifest path; default = out_root/{split}_manifest.jsonl")
    ap.add_argument("--strict-affine", action="store_true",
                    help="reject scans whose mask affine differs from raw CT affine")
    args = ap.parse_args()

    if args.reports_csv is None:
        csv_name = "train_reports.csv" if args.split == "train" else "validation_reports.csv"
        args.reports_csv = args.ct_root / "reports" / csv_name
    if args.manifest is None:
        args.out_root.mkdir(parents=True, exist_ok=True)
        args.manifest = args.out_root / f"{args.split}_manifest.jsonl"

    mask_root = MASK_ROOTS[args.split]
    embed_split_dir = args.embed_root / args.split
    out_dir = args.out_root / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    stems = build_stem_list(args.reports_csv, args.max_samples)
    print(f"[extract-labels] split={args.split} n_stems={len(stems)} "
          f"out={out_dir} workers={args.workers} labels={args.labels_yaml}",
          flush=True)

    t0 = time.time()
    init_args = (str(args.labels_yaml), str(mask_root), str(embed_split_dir),
                 str(args.ct_root), str(out_dir), bool(args.strict_affine))

    n_ok = n_skip = n_err = 0
    counts: dict[str, int] = {}
    with open(args.manifest, "a") as f_manifest, \
         mp.Pool(processes=args.workers, initializer=_init_worker,
                 initargs=init_args) as pool:
        for i, entry in enumerate(pool.imap_unordered(_process_one, stems, chunksize=4), 1):
            counts[entry["status"]] = counts.get(entry["status"], 0) + 1
            if entry["status"] == "ok":
                n_ok += 1
            elif entry["status"] == "skipped_exists":
                n_skip += 1
            else:
                n_err += 1
            f_manifest.write(json.dumps(entry) + "\n")
            if i % 100 == 0 or i == len(stems):
                dt = time.time() - t0
                rate = i / max(dt, 1e-6)
                eta_s = (len(stems) - i) / max(rate, 1e-6)
                print(f"[extract-labels] {i}/{len(stems)} ok={n_ok} skip={n_skip} "
                      f"err={n_err} ({rate:.1f} scan/s, ETA {eta_s/60:.1f}m) "
                      f"counts={counts}", flush=True)

    dt = time.time() - t0
    print(f"[extract-labels] DONE {args.split}: ok={n_ok} skip={n_skip} err={n_err} "
          f"in {dt/60:.1f}m ({len(stems)/max(dt,1e-6):.2f} scan/s)")
    print(f"[extract-labels] manifest -> {args.manifest}")
    print(f"[extract-labels] cache    -> {out_dir}")


if __name__ == "__main__":
    main()
