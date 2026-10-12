"""Sidecar rewrite: derive (K=64, 13824) v3 weights from (K=63, 13824) v2
weights by dropping two dead slots and appending 3 external lesion masks.

  drop  slot 59  lung_tumor   (VISTA-23)   0 / 25,653 fires on CT-RATE
  drop  slot 62  bone_lesion  (VISTA-128)  0 / 25,653 fires on CT-RATE
  concat lung_nodules.nii.gz              (LUNA16 nodule detections)
  concat pleural_effusion.nii.gz          (TotalSeg effusion head)
  concat pericardial_effusion.nii.gz      (TotalSeg effusion head)

Does NOT recompute the 61 surviving anatomy slots -- reads them straight
from the existing anatomical_weights cache.

Input:
    /workspace/data/ct_rate_embeddings/anatomical_weights/{split}/{stem}.pt
    /workspace/data/ct_rate/masks_symbolic_vista/ct_rate_{train,val}/{stem}/
        lung_nodules.nii.gz
        pleural_effusion.nii.gz
        pericardial_effusion.nii.gz
Output:
    /workspace/data/ct_rate_embeddings/anatomical_weights_v3/{split}/{stem}.pt
        weights:        (66, 13824) fp16
        format_version: "anatomical_weights_v3"
        num_slots:      66
        labels_yaml:    image_route/configs/anatomical_labels_v3.yaml

Runtime: ~15-25 min on 32 workers for 27k CT-RATE scans (CPU-only).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torchio as tio

from medregion_preprocess.anatomical_pool import (
    N_PATCHES,
    build_mask_transform,
    mask_to_patch_weights,
)

# External mask filenames in slot-order (63, 64, 65).
LESION_FILES = [
    "lung_nodules.nii.gz",         # slot 63
    "pleural_effusion.nii.gz",     # slot 64
    "pericardial_effusion.nii.gz", # slot 65
]

MASKS_SYMBOLIC_ROOT = {
    "train":      "/workspace/data/ct_rate/masks_symbolic_vista/ct_rate_train",
    "validation": "/workspace/data/ct_rate/masks_symbolic_vista/ct_rate_val",
}

_WORKER_CTX: dict = {}


def _init_worker(existing_root: str, split_root: str, out_dir: str,
                 labels_yaml: str) -> None:
    _WORKER_CTX["existing"] = Path(existing_root)
    _WORKER_CTX["masks"]    = Path(split_root)
    _WORKER_CTX["out"]      = Path(out_dir)
    _WORKER_CTX["labels_yaml"] = labels_yaml
    _WORKER_CTX["transform"]   = build_mask_transform()


def _external_weights(stem: str) -> np.ndarray:
    """Load 3 external NIfTIs for `stem`, produce (3, 13824) fp32 weights.
    Missing files become an all-zero row."""
    scan_dir = _WORKER_CTX["masks"] / stem
    out = np.zeros((3, N_PATCHES), dtype=np.float32)
    for i, fname in enumerate(LESION_FILES):
        p = scan_dir / fname
        if not p.exists():
            continue
        im = nib.load(str(p))
        arr = np.asarray(im.dataobj, dtype=np.uint8)
        # Binarize (source is binary but be safe if any non-zero label)
        arr = (arr > 0).astype(np.uint8)
        label_map = tio.LabelMap(tensor=arr[None, ...], affine=im.affine)
        mask_192 = _WORKER_CTX["transform"](label_map).data[0].numpy().astype(np.uint8)
        # Single-slot compute: reuse mask_to_patch_weights with [[1]]; grab row 0.
        row = mask_to_patch_weights(mask_192, [[1]])[0]        # (13824,) fp32
        out[i] = row
    return out


def _process_one(volume_name: str) -> dict:
    stem = volume_name.replace(".nii.gz", "")
    out_p = _WORKER_CTX["out"] / f"{stem}.pt"
    if out_p.exists():
        return {"stem": stem, "status": "skipped_exists"}
    try:
        # 1) Load existing (K=63, 13824) fp16 tensor.
        in_p = _WORKER_CTX["existing"] / f"{stem}.pt"
        if not in_p.exists():
            return {"stem": stem, "status": "no_existing", "path": str(in_p)}
        blob = torch.load(in_p, weights_only=False)
        W63 = blob["weights"]                                  # (63, 13824) fp16
        if W63.shape != (63, N_PATCHES):
            return {"stem": stem, "status": "unexpected_shape",
                    "shape": tuple(W63.shape)}

        # 2) Drop dead lesion slots 59 (lung_tumor, VISTA-23) and 62
        # (bone_lesion, VISTA-128). Full sweep confirmed 0 / 25,653 fires on
        # CT-RATE. Keep slots 0-58 + 60 + 61 -> (K=61, 13824).
        keep_idx = [i for i in range(63) if i not in (59, 62)]
        W61 = W63[keep_idx]                                     # (61, 13824) fp16

        # 3) Compute the 3 external lesion rows.
        ext = _external_weights(stem)                          # (3, 13824) fp32
        W3 = torch.from_numpy(ext).to(torch.float16)

        # 4) Concat -> (64, 13824)
        W64 = torch.cat([W61, W3], dim=0)

        # 5) Save with new format version.
        _WORKER_CTX["out"].mkdir(parents=True, exist_ok=True)
        payload = {
            "weights": W64,
            "format_version": "anatomical_weights_v3",
            "num_slots": 64,
            "labels_yaml": _WORKER_CTX["labels_yaml"],
        }
        tmp_p = out_p.with_suffix(".pt.tmp")
        torch.save(payload, tmp_p)
        tmp_p.rename(out_p)

        covered_new = [int((ext[i] > 0).any()) for i in range(3)]
        return {"stem": stem, "status": "ok",
                "lesion_present": covered_new}
    except Exception as e:  # noqa: BLE001
        return {"stem": stem, "status": "error",
                "error": f"{type(e).__name__}: {e}"}


def _build_stem_list(reports_csv: Path, max_samples: int | None) -> list[str]:
    """Same dedup rule as extract_anatomical_token_labels.py."""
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
    ap.add_argument("--existing-root", type=Path,
                    default=Path("/workspace/data/ct_rate_embeddings/anatomical_weights"),
                    help="Root of the K=63 sidecar cache produced by extract_anatomical_token_labels.py")
    ap.add_argument("--out-root", type=Path,
                    default=Path("/workspace/data/ct_rate_embeddings/anatomical_weights_v3"))
    ap.add_argument("--reports-csv", type=Path, default=None,
                    help="If unset, uses /workspace/data/ct_rate/reports/{split}_reports.csv")
    ap.add_argument("--labels-yaml", type=str,
                    default="image_route/configs/anatomical_labels_v3.yaml",
                    help="Stamped into each output for silent-drift protection.")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=None)
    a = ap.parse_args()

    reports_csv = a.reports_csv or Path(
        f"/workspace/data/ct_rate/reports/{'train_stratified_seed0' if a.split=='train' else a.split}_reports.csv"
    )
    if not reports_csv.exists():
        # Fall back to the non-stratified train CSV if the stratified one is absent
        reports_csv = Path(f"/workspace/data/ct_rate/reports/{a.split}_reports.csv")
    if not reports_csv.exists():
        raise SystemExit(f"reports CSV not found: {reports_csv}")

    existing_split = a.existing_root / ("train" if a.split == "train" else "validation")
    out_split = a.out_root / ("train" if a.split == "train" else "validation")
    masks_split = MASKS_SYMBOLIC_ROOT[a.split]

    stems = _build_stem_list(reports_csv, a.max_samples)
    print(f"[v3-extend] split={a.split}  n={len(stems)}  workers={a.workers}")
    print(f"[v3-extend] existing_root={existing_split}")
    print(f"[v3-extend] masks_root={masks_split}")
    print(f"[v3-extend] out_root={out_split}", flush=True)

    out_split.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stats = {"ok": 0, "skipped_exists": 0, "no_existing": 0, "error": 0,
             "unexpected_shape": 0}
    lesion_hits = [0, 0, 0]
    errors: list[dict] = []
    with mp.Pool(a.workers,
                 initializer=_init_worker,
                 initargs=(str(existing_split), masks_split, str(out_split),
                           a.labels_yaml)) as pool:
        for i, r in enumerate(pool.imap_unordered(_process_one, stems, chunksize=8)):
            stats[r["status"]] = stats.get(r["status"], 0) + 1
            if r["status"] == "ok":
                for j, hit in enumerate(r["lesion_present"]):
                    lesion_hits[j] += hit
            elif r["status"] == "error":
                errors.append(r)
            if (i + 1) % 500 == 0 or (i + 1) == len(stems):
                dt = time.time() - t0
                rate = (i + 1) / dt if dt else 0
                print(f"  {i+1}/{len(stems)} scans  ({rate:.1f}/s)  "
                      f"ok={stats['ok']} skip={stats['skipped_exists']} err={stats['error']}",
                      flush=True)

    dt = time.time() - t0
    print(f"[v3-extend] done in {dt/60:.1f} min. stats={stats}")
    print(f"[v3-extend] lesion presence: nodule={lesion_hits[0]}  "
          f"pleural_eff={lesion_hits[1]}  pericard_eff={lesion_hits[2]}  "
          f"(out of {stats['ok']} successful scans)")
    if errors:
        print(f"[v3-extend] first 5 errors:")
        for e in errors[:5]:
            print(f"  {e}")


if __name__ == "__main__":
    main()
